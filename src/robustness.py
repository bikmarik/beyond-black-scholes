"""Reproduce the pricing audit and exploratory robustness runs (OpenAI Codex)."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.audit import audit_bounds, audit_ledger, audit_merton
from .analysis.inference import paired_mean
from .estimation.calibration import Physical, fit_options, fit_physical, read_spot
from .estimation.model_calibration import AdditionalModels, calibrate_additional
from .experiment import block_ranges
from .models.options import Heston, HestonGreeks
from .simulation.config import ALL_MODEL_MIX, COMPOSITIONS, DESIGN, DT, HEDGING_MODELS
from .simulation.market import ExtendedPricing, build_book, simulate

RETURN_CAPS = (0.02, 0.03, DESIGN.return_band, 0.06, 0.08)


def run_followup_blocks(
    indices: range,
    physical: Physical,
    heston: Heston,
    models: AdditionalModels,
) -> pd.DataFrame:
    """Run one partition of the matched cap and seven-model diversification study.

    Args:
        indices: Seed-block indices to process.
        physical: Fitted fundamental and spot parameters.
        heston: Frozen Heston parameters.
        models: Frozen Merton, Bates, GARCH, and price-correction fits.

    Returns:
        One row per market, depth, return cap, and block run in the study.
    """
    min_tau = min(DESIGN.expiries_days) / 365 - DESIGN.steps * DT
    max_tau = max(DESIGN.expiries_days) / 365
    greeks = HestonGreeks(min_tau, max_tau, heston)
    bates = HestonGreeks(min_tau, max_tau, models.bates, models.bates_jumps)
    pricing = ExtendedPricing(models.merton, bates, models.garch, models.ml)
    arms = (*COMPOSITIONS, ALL_MODEL_MIX)
    seeds = np.random.SeedSequence(DESIGN.seed).spawn(DESIGN.blocks)
    rows: list[dict[str, int | float | str]] = []
    for block in indices:
        for cap in RETURN_CAPS:
            liquidity = (
                DESIGN.liquidity if cap == DESIGN.return_band else (DESIGN.baseline,)
            )
            design = replace(DESIGN, liquidity=liquidity, return_band=cap)
            book = build_book(physical, design, arms, mix_rotation=block)
            result = simulate(
                block,
                seeds[block],
                physical,
                greeks,
                book,
                design,
                pricing=pricing,
                audit=True,
            )
            rows.extend({"return_cap": cap, **row} for row in result.rows)
    return pd.DataFrame(rows)


def followup_tables(
    runs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize paired cap and diversity effects and common-state gamma.

    Args:
        runs: Matched follow-up outcomes across caps, depths, and arms.

    Returns:
        Cap sensitivity, mixed-seven comparisons, and state-matched gamma tables.
    """
    baseline = runs[runs["liquidity"] == DESIGN.baseline]
    summary = (
        baseline.groupby(["return_cap", "composition"], sort=True)[
            ["drawdown", "capped_after_burn", "capped_in_window"]
        ]
        .mean()
        .reset_index()
    )
    summary["post_burn_hit_pct"] = (
        100 * summary["capped_after_burn"] / (DESIGN.steps - DESIGN.burn)
    )
    summary["shock_window_hit_pct"] = 100 * summary["capped_in_window"] / DESIGN.window
    cap_paired = baseline.pivot(
        index="block", columns=["composition", "return_cap"], values="drawdown"
    )
    cap_stats = []
    for row in summary.itertuples(index=False):
        group = cap_paired[row.composition]
        effect = paired_mean(
            10_000 * (group[row.return_cap] - group[DESIGN.return_band]).to_numpy(),
            "less",
            DESIGN.seed + 75,
        )
        cap_stats.append(
            {
                "change_from_frozen_bp": effect.effect,
                "change_ci_low_bp": effect.ci_low,
                "change_ci_high_bp": effect.ci_high,
            }
        )
    summary = pd.concat([summary, pd.DataFrame(cap_stats)], axis=1)
    frozen = runs[runs["return_cap"] == DESIGN.return_band]
    paired = frozen.pivot(
        index="block",
        columns=["liquidity", "composition"],
        values=["drawdown", "synchronisation", "hedge_rmse_bp"],
    )
    mix_rows = []
    for depth in DESIGN.liquidity:
        for metric, scale in (
            ("drawdown", 10_000),
            ("synchronisation", 1),
            ("hedge_rmse_bp", 1),
        ):
            cell = paired[metric][depth]
            comparisons = {name: cell[name] for name in (*HEDGING_MODELS, "Mixed")}
            comparisons["Mean single-model arm"] = cell[list(HEDGING_MODELS)].mean(
                axis=1
            )
            for name, reference in comparisons.items():
                effect = paired_mean(
                    ((cell[ALL_MODEL_MIX] - reference) * scale).to_numpy(),
                    "less",
                    DESIGN.seed + 79,
                )
                mix_rows.append(
                    {
                        "liquidity": depth,
                        "metric": metric,
                        "benchmark": name,
                        "blocks": effect.n,
                        "effect": effect.effect,
                        "ci_low": effect.ci_low,
                        "ci_high": effect.ci_high,
                    }
                )
    gamma = frozen.groupby(["liquidity", "composition"], sort=True)[
        ["gamma_live_btc_per_pct", "gamma_common_btc_per_pct"]
    ].agg(["mean", "std"])
    gamma.columns = [f"{metric}_{stat}" for metric, stat in gamma.columns]
    gamma = gamma.reset_index()
    gamma["state_difference_btc_per_pct"] = (
        gamma["gamma_live_btc_per_pct_mean"] - gamma["gamma_common_btc_per_pct_mean"]
    )
    return summary, pd.DataFrame(mix_rows), gamma


def run_followup(data: Path, output: Path, workers: int) -> None:
    """Calibrate once, check pricing and a baseline ledger, and write robustness tables.

    Args:
        data: Path to the included spot and option data extracts.
        output: Destination for the audit and follow-up simulations.
        workers: Number of independent processes to use for seed blocks.
    """
    output.mkdir(parents=True, exist_ok=True)
    quotes_path = data / "deribit_btc_snapshot.csv"
    spot = read_spot(data / "btc_spot_hourly.csv")
    physical = fit_physical(spot)
    heston_fit, quotes = fit_options(quotes_path, spot)
    models, quotes, _ = calibrate_additional(spot, quotes, heston_fit.params)
    summary = audit_merton(models.merton)
    (output / "merton_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    bounds, fit_scores = audit_bounds(
        quotes_path, spot, quotes, heston_fit.params, models
    )
    bounds.to_csv(output / "calibration_bounds.csv", index=False)
    fit_scores.to_csv(output / "calibration_bound_fits.csv", index=False)

    design = replace(DESIGN, liquidity=(DESIGN.baseline,))
    min_tau = min(design.expiries_days) / 365 - design.steps * DT
    max_tau = max(design.expiries_days) / 365
    greeks = HestonGreeks(min_tau, max_tau, heston_fit.params)
    bates = HestonGreeks(min_tau, max_tau, models.bates, models.bates_jumps)
    pricing = ExtendedPricing(models.merton, bates, models.garch, models.ml)
    block = simulate(
        0,
        np.random.SeedSequence(DESIGN.seed).spawn(DESIGN.blocks)[0],
        physical,
        greeks,
        build_book(physical, design, (*COMPOSITIONS, ALL_MODEL_MIX)),
        design,
        retain=True,
        pricing=pricing,
        audit=True,
    )
    fees, metrics = audit_ledger(block, heston_fit.params, physical.theta, design)
    fees.to_csv(output / "fee_checks.csv", index=False)
    metrics.to_csv(output / "metric_checks.csv", index=False)
    for field in ("spot_usd", "fundamental_usd", "composition"):
        if field not in block.paths:
            raise RuntimeError(f"The baseline example is missing {field}.")
    np.savez_compressed(
        output / "baseline_paths.npz",
        spot=block.paths["spot_usd"],
        fundamental=block.paths["fundamental_usd"],
        composition=block.paths["composition"],
    )
    print(
        "Pricing, bounds, fees, and portfolio metrics audited. Running sensitivity blocks.",
        flush=True,
    )
    if workers == 1:
        runs = run_followup_blocks(
            range(DESIGN.blocks), physical, heston_fit.params, models
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(
                    run_followup_blocks, part, physical, heston_fit.params, models
                )
                for part in block_ranges(workers)
            ]
            runs = pd.concat([job.result() for job in jobs], ignore_index=True)
    assert (
        runs.groupby(["return_cap", "liquidity", "composition"])["block"].nunique()
        == DESIGN.blocks
    ).all()
    runs.to_csv(output / "robustness_runs.csv", index=False)
    for name, table in zip(
        ("return_cap", "mixed_seven", "gamma"), followup_tables(runs), strict=True
    ):
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(runs):,} matched follow-up runs to {output}.", flush=True)


def main() -> None:
    """Parse command-line options and run the checks and simulations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("assets/results/final_checks")
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= DESIGN.blocks:
        parser.error(f"--workers must be between 1 and {DESIGN.blocks}")
    run_followup(args.data, args.output, args.workers)


if __name__ == "__main__":
    main()
