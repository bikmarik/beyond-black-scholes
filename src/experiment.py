"""Reproduce the frozen experiment and its tables (OpenAI Codex)."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Iterator
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .analysis.inference import analyse, model_diagnostics
from .estimation.calibration import (
    SPLIT,
    Physical,
    fit_options,
    fit_physical,
    read_spot,
)
from .estimation.model_calibration import AdditionalModels, calibrate_additional
from .models.options import Heston, HestonGreeks
from .simulation.config import COMPOSITIONS, DESIGN, DT, MODEL_FAMILIES
from .simulation.market import ExtendedPricing, build_book, return_facts, simulate


def write_tape(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write named market arrays as a compressed, pickle-free NumPy archive.

    Args:
        path: Output NPZ path.
        arrays: Array names and data to write.

    Raises:
        OSError: If the output cannot be written.
        ValueError: If an array requires pickle serialization.
    """
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as stream:
                np.save(stream, array, allow_pickle=False)


def run_blocks(
    indices: range,
    physical: Physical,
    params: Heston,
    models: AdditionalModels,
    ledger: str,
    output: Path,
) -> pd.DataFrame:
    """Run a seed-block partition and persist the requested individual ledgers.

    Args:
        indices: Independent seed-block indices assigned to this process.
        physical: Fitted spot and fundamental variance parameters.
        params: Fitted Heston pricing parameters.
        models: Fitted parameters for the additional hedgers.
        ledger: The retention mode, either example or all.
        output: Destination an initialized parent process created for execution artifacts.

    Returns:
        A row for each market outcome in the partition.
    """
    min_tau = min(DESIGN.expiries_days) / 365 - DESIGN.steps * DT
    max_tau = max(DESIGN.expiries_days) / 365
    greeks = HestonGreeks(min_tau, max_tau, params)
    bates = HestonGreeks(min_tau, max_tau, models.bates, models.bates_jumps)
    pricing = ExtendedPricing(models.merton, bates, models.garch, models.ml)
    book = build_book(physical)
    children = np.random.SeedSequence(DESIGN.seed).spawn(DESIGN.blocks)
    rows = []
    for index in indices:
        retain = index == 0 or ledger == "all"
        result = simulate(
            index,
            children[index],
            physical,
            greeks,
            book,
            retain=retain,
            pricing=pricing,
        )
        rows.extend(result.rows)
        if retain:
            write_tape(output / "ledgers" / f"block_{index:02}.npz", result.paths)
            if index == 0:
                fields = (
                    "spot_usd",
                    "fundamental_usd",
                    "physical_variance",
                    "liquidity",
                    "composition",
                    "hedge_fill_btc",
                    "signed_gamma_btc_per_usd",
                )
                write_tape(
                    output / "example_paths.npz",
                    {field: result.paths[field] for field in fields},
                )
        if (index + 1) % 10 == 0:
            print(f"Finished through block {index + 1} in one partition", flush=True)
    return pd.DataFrame(rows)


def block_ranges(workers: int) -> Iterator[range]:
    """Partition independent seed indices into contiguous, nonempty ranges."""
    size, remainder = divmod(DESIGN.blocks, workers)
    start = 0
    for worker in range(workers):
        stop = start + size + (worker < remainder)
        yield range(start, stop)
        start = stop


def run_experiment(data: Path, output: Path, workers: int, ledger: str) -> None:
    """Calibrate the models, run matched markets, and write research outputs.

    Args:
        data: Directory containing the spot candles and option quotes.
        output: Destination for calibration, outcomes, and ledgers.
        workers: Number of independent processes used for seed blocks.
        ledger: The retention mode, either example or all.

    Raises:
        ValueError: If workers cannot partition the configured seed blocks or inputs are invalid.
        RuntimeError: If calibration fails.
    """
    if not 1 <= workers <= DESIGN.blocks:
        raise ValueError(f"--workers must be between 1 and {DESIGN.blocks}.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "ledgers").mkdir(exist_ok=True)
    spot_path = data / "btc_spot_hourly.csv"
    quotes_path = data / "deribit_btc_snapshot.csv"
    spot = read_spot(spot_path)
    physical = fit_physical(spot)
    option_fit, quotes = fit_options(quotes_path, spot)
    models, quotes, model_fit = calibrate_additional(spot, quotes, option_fit.params)
    calibration = {
        "physical": asdict(physical),
        "option_fit": asdict(option_fit),
        "inputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (spot_path, quotes_path)
        },
        "design": asdict(DESIGN),
        "compositions": COMPOSITIONS,
        "families": dict(MODEL_FAMILIES),
        "additional_model_params": asdict(models),
        "additional_model_fit": model_fit,
    }
    (output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    quotes.to_csv(output / "option_fit.csv", index=False)
    print(
        f"Calibrated using {physical.train_hours} training hours and {option_fit.quotes} quotes.",
        flush=True,
    )
    if workers == 1:
        runs = run_blocks(
            range(DESIGN.blocks),
            physical,
            option_fit.params,
            models,
            ledger,
            output,
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(
                    run_blocks,
                    part,
                    physical,
                    option_fit.params,
                    models,
                    ledger,
                    output,
                )
                for part in block_ranges(workers)
            ]
            runs = pd.concat([job.result() for job in jobs], ignore_index=True)
    runs.to_csv(output / "runs.csv", index=False)
    comparisons = model_diagnostics(runs)
    comparisons.to_csv(output / "model_comparison.csv", index=False)
    comparisons.loc[comparisons["model"] == "Leland"].drop(
        columns=["model", "family"]
    ).to_csv(output / "leland_comparison.csv", index=False)
    for name, result in zip(
        ("hypotheses", "contrasts", "sensitivity"), analyse(runs), strict=True
    ):
        result.to_csv(output / f"{name}.csv", index=False)
    observed_returns = np.log(spot["close"]).diff().loc[spot.index >= SPLIT].to_numpy()
    observed = {"composition": "Binance holdout", **return_facts(observed_returns)}
    baseline = runs.loc[runs["liquidity"] == DESIGN.baseline]
    sim = baseline.groupby("composition")[list(return_facts(observed_returns))].median()
    pd.concat([pd.DataFrame([observed]), sim.reset_index()], ignore_index=True).to_csv(
        output / "validation.csv", index=False
    )
    print(f"Wrote {len(runs)} runs to {output}.", flush=True)


def main() -> None:
    """Parse command-line arguments and run the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("assets/results"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ledger", choices=("example", "all"), default="example")
    args = parser.parse_args()
    if not 1 <= args.workers <= DESIGN.blocks:
        parser.error(f"--workers must be between 1 and {DESIGN.blocks}")
    run_experiment(args.data, args.output, args.workers, args.ledger)


if __name__ == "__main__":
    main()
