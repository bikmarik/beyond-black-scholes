"""Compare matched diversity levels with balanced alternative model mixes (OpenAI Codex)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.diversity_regression import fit_diversity_regression
from .analysis.inference import paired_mean
from .estimation.calibration import Physical, fit_options, fit_physical, read_spot
from .estimation.model_calibration import AdditionalModels, calibrate_additional
from .experiment import block_ranges
from .models.options import Heston, HestonGreeks
from .simulation.config import ALL_MODEL_MIX, DESIGN, DT, HEDGERS, HEDGING_MODELS
from .simulation.market import ExtendedPricing, build_book, simulate


@dataclass(frozen=True)
class Mix:
    """Describe a diversification treatment.

    Attributes:
        label: Short arm identifier stored in the experiment.
        models: Constituent pricing models in rotation order.
        proposed: Whether this is the combination named in the research checklist.
        existing: Whether the cap-study runs already contain this arm at all five depths.
    """

    label: str
    models: tuple[str, ...]
    proposed: bool = False
    existing: bool = False


def diversity_design() -> tuple[Mix, ...]:
    """Return every nonempty subset of the seven models.

    Returns:
        The seven single-model arms and all 120 mixed arms.
    """
    pairs = tuple(combinations(HEDGING_MODELS, 2))
    quintets = tuple(combinations(HEDGING_MODELS, 5))
    # Keep identifiers already issued to the first seven triples. The full
    # enumeration appends the remaining 28 triples after those IDs.
    cycle = ("BS", "Heston", "Merton", "Leland", "Bates", "BS + GARCH", "BS + ML")
    first_triples = tuple(
        tuple(cycle[(index + offset) % 7] for offset in (0, 1, 3)) for index in range(7)
    )
    existing_triples = {frozenset(models) for models in first_triples}
    triples = first_triples + tuple(
        models
        for models in combinations(HEDGING_MODELS, 3)
        if frozenset(models) not in existing_triples
    )
    proposed = {
        2: {"BS", "Heston"},
        3: {"BS", "Heston", "Leland"},
        5: {"BS", "Heston", "Leland", "Merton", "Bates"},
    }
    design = [Mix(model, (model,), existing=True) for model in HEDGING_MODELS]
    for group in (
        pairs,
        triples,
        tuple(combinations(HEDGING_MODELS, 4)),
        quintets,
        tuple(combinations(HEDGING_MODELS, 6)),
    ):
        for index, models in enumerate(group, start=1):
            level = len(models)
            is_proposed = set(models) == proposed.get(level)
            if level == 2 and is_proposed:
                design.append(
                    Mix("Mixed", ("BS", "Heston"), proposed=True, existing=True)
                )
            else:
                design.append(Mix(f"D{level}-{index:02}", models, proposed=is_proposed))
    design.append(Mix(ALL_MODEL_MIX, HEDGING_MODELS, proposed=True, existing=True))
    return tuple(design)


def run_new_mixes(
    indices: range,
    physical: Physical,
    heston: Heston,
    models: AdditionalModels,
    combinations_to_run: tuple[Mix, ...],
) -> pd.DataFrame:
    """Run new mixtures using the original option book and seed blocks.

    Args:
        indices: Seed-block indices assigned to this process.
        physical: Fitted fundamental and spot parameters.
        heston: Frozen Heston parameters.
        models: Other fitted pricing and volatility parameters.
        combinations_to_run: Additional mixture compositions.

    Returns:
        One row per market, depth, and seed block.
    """
    min_tau = min(DESIGN.expiries_days) / 365 - DESIGN.steps * DT
    max_tau = max(DESIGN.expiries_days) / 365
    greeks = HestonGreeks(min_tau, max_tau, heston)
    bates = HestonGreeks(min_tau, max_tau, models.bates, models.bates_jumps)
    pricing = ExtendedPricing(models.merton, bates, models.garch, models.ml)
    arms = tuple(mix.label for mix in combinations_to_run)
    assignments = {mix.label: mix.models for mix in combinations_to_run}
    seeds = np.random.SeedSequence(DESIGN.seed).spawn(DESIGN.blocks)
    rows: list[dict[str, int | float | str]] = []
    for index in indices:
        book = build_book(
            physical, DESIGN, arms, mix_rotation=index, mixed_sets=assignments
        )
        result = simulate(index, seeds[index], physical, greeks, book, pricing=pricing)
        rows.extend(result.rows)
    return pd.DataFrame(rows)


def allocation_shares(blocks: np.ndarray, level: int) -> np.ndarray:
    """Return actual member shares for the given seed-block rotations.

    Args:
        blocks: Seed block IDs.
        level: Number of constituent models.

    Returns:
        One allocation fraction per block and constituent model.
    """
    assignment = (np.arange(HEDGERS)[None, :] + blocks[:, None]) % level
    return np.stack(
        [(assignment == member).mean(axis=1) for member in range(level)], axis=1
    )


def summarize_diversity(
    runs: pd.DataFrame,
    design: tuple[Mix, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate differences from the same models trading in homogeneous markets.

    Args:
        runs: Complete matched outcomes across combinations, liquidity and seeds.
        design: Constituent model and rotation definitions for each arm.

    Returns:
        Pointwise paired effects for each mixture and for each diversity level.

    Raises:
        ValueError: If any market, depth or seed block is missing or repeated.
    """
    expected_arms = {mix.label for mix in design}
    counts = runs.groupby(["liquidity", "composition"])["block"].nunique()
    expected = pd.MultiIndex.from_product(
        [DESIGN.liquidity, sorted(expected_arms)], names=["liquidity", "composition"]
    )
    if (
        set(counts.index) != set(expected)
        or not counts.reindex(expected).eq(DESIGN.blocks).all()
    ):
        raise ValueError(
            "The diversity analysis requires all arms and seeds at all depths."
        )
    pivot = runs.pivot(
        index="block",
        columns=["liquidity", "composition"],
        values=["drawdown", "synchronisation", "hedge_rmse_bp"],
    )
    indices = pivot.index.to_numpy(dtype=int)
    if (
        not np.array_equal(indices, np.arange(DESIGN.blocks))
        or not np.isfinite(pivot.to_numpy()).all()
    ):
        raise ValueError(
            "The diversity analysis requires original seed IDs and finite outcomes."
        )
    combinations_table, levels_table = [], []
    for depth in DESIGN.liquidity:
        for metric, scale in (
            ("drawdown", 10_000),
            ("synchronisation", 1),
            ("hedge_rmse_bp", 1),
        ):
            cell = pivot[metric][depth]
            level_differences: dict[int, list[np.ndarray]] = {}
            for mix in design:
                level = len(mix.models)
                if level == 1:
                    continue
                homogeneous = cell[list(mix.models)].to_numpy()
                shares = allocation_shares(indices, level)
                # The actual count weights matter for the 24/23/23 allocation.
                benchmark = (homogeneous * shares).sum(axis=1)
                mixed = cell[mix.label].to_numpy()
                differences = scale * (mixed - benchmark)
                effect = paired_mean(differences, "less", DESIGN.seed + 87)
                level_differences.setdefault(level, []).append(differences)
                row: dict[str, int | float | str | bool] = {
                    "liquidity": depth,
                    "metric": metric,
                    "level": level,
                    "combination": mix.label,
                    "models": " | ".join(mix.models),
                    "proposed": mix.proposed,
                    "blocks": effect.n,
                    "mixture_mean": float(mixed.mean()) * scale,
                    "weighted_homogeneous_mean": float(benchmark.mean()) * scale,
                    "effect": effect.effect,
                    "ci_low": effect.ci_low,
                    "ci_high": effect.ci_high,
                }
                if metric == "drawdown":
                    # Simultaneous component intervals account for selection
                    # of the constituent with the lowest average drawdown.
                    best = int(homogeneous.mean(axis=0).argmin())
                    family = replace(DESIGN, alpha=DESIGN.alpha / level)
                    individual = [
                        paired_mean(
                            scale * (mixed - homogeneous[:, member]),
                            "less",
                            DESIGN.seed + 91,
                            family,
                        )
                        for member in range(level)
                    ]
                    row.update(
                        {
                            "best_homogeneous_model": mix.models[best],
                            "best_homogeneous_mean_bp": float(
                                homogeneous[:, best].mean()
                            )
                            * scale,
                            "effect_vs_best_bp": individual[best].effect,
                            "ci_low_vs_best_bp": max(
                                item.ci_low for item in individual
                            ),
                            "ci_high_vs_best_bp": max(
                                item.ci_high for item in individual
                            ),
                        }
                    )
                combinations_table.append(row)
            for level, effects in sorted(level_differences.items()):
                # Average within each shared seed before computing uncertainty.
                effects_array = np.stack(effects)
                pooled = paired_mean(
                    effects_array.mean(axis=0), "less", DESIGN.seed + 89
                )
                by_mix = effects_array.mean(axis=1)
                levels_table.append(
                    {
                        "liquidity": depth,
                        "metric": metric,
                        "level": level,
                        "combinations": len(effects),
                        "blocks": pooled.n,
                        "effect": pooled.effect,
                        "ci_low": pooled.ci_low,
                        "ci_high": pooled.ci_high,
                        "smallest_combo_effect": float(by_mix.min()),
                        "largest_combo_effect": float(by_mix.max()),
                    }
                )
    comparisons = pd.DataFrame(combinations_table)
    average_outcomes = comparisons.groupby(
        ["liquidity", "metric", "level"], as_index=False
    )[["mixture_mean", "weighted_homogeneous_mean"]].mean()
    levels = pd.DataFrame(levels_table).merge(
        average_outcomes, on=["liquidity", "metric", "level"], validate="one_to_one"
    )
    return comparisons, levels


def run_diversity(
    data: Path,
    followup: Path,
    output: Path,
    workers: int,
    reuse_runs: tuple[Path, ...] = (),
) -> None:
    """Run new combinations and join the existing audited benchmark blocks.

    Args:
        data: Directory containing exchange data extracts.
        followup: Audited cap-study and seven-model mixture outcomes.
        output: Destination for run-level tables and effect summaries.
        workers: Number of independent worker processes.
        reuse_runs: Previously completed mixtures with the same arm IDs and seed design.
    """
    plan = diversity_design()
    already_run = [entry.label for entry in plan if entry.existing]
    published = pd.read_csv(followup)
    existing = published[
        (published["return_cap"] == DESIGN.return_band)
        & published["composition"].isin(already_run)
    ]
    columns = [
        "block",
        "composition",
        "liquidity",
        "drawdown",
        "synchronisation",
        "hedge_rmse_bp",
    ]
    if len(existing) != len(already_run) * len(DESIGN.liquidity) * DESIGN.blocks:
        raise ValueError(
            "The audited benchmark file does not have all required blocks."
        )
    configured = {entry.label for entry in plan}
    parts = [existing[columns]]
    keys = ["block", "composition", "liquidity"]
    for path in reuse_runs:
        cached = pd.read_csv(path, usecols=columns)
        if not set(cached["composition"]).issubset(configured):
            raise ValueError(f"{path} contains unknown mixture labels.")
        parts.append(cached.loc[~cached["composition"].isin(already_run)])
    outcomes = pd.concat(parts, ignore_index=True)
    if outcomes.duplicated(keys).any():
        raise ValueError(
            "Reused runs overlap for at least one mixture, depth, and seed."
        )
    count_per_arm = outcomes.groupby("composition")["block"].size()
    expected_count = DESIGN.blocks * len(DESIGN.liquidity)
    if count_per_arm.ne(expected_count).any():
        raise ValueError("Only complete mixture panels can be reused.")
    missing = tuple(entry for entry in plan if entry.label not in count_per_arm)
    if missing:
        spot = read_spot(data / "btc_spot_hourly.csv")
        physical = fit_physical(spot)
        heston_fit, quotes = fit_options(data / "deribit_btc_snapshot.csv", spot)
        models, _, _ = calibrate_additional(spot, quotes, heston_fit.params)
        print(
            f"Running {len(missing)} new mixes across five depths and 50 matched blocks.",
            flush=True,
        )
        if workers == 1:
            fresh = run_new_mixes(
                range(DESIGN.blocks), physical, heston_fit.params, models, missing
            )
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [
                    pool.submit(
                        run_new_mixes,
                        part,
                        physical,
                        heston_fit.params,
                        models,
                        missing,
                    )
                    for part in block_ranges(workers)
                ]
                fresh = pd.concat([job.result() for job in jobs], ignore_index=True)
        outcomes = pd.concat([outcomes, fresh[columns]], ignore_index=True)
    combinations_table, levels_table = summarize_diversity(outcomes, plan)
    shares = np.zeros((len(outcomes), len(HEDGING_MODELS)))
    for entry in plan:
        mask = outcomes["composition"].to_numpy() == entry.label
        lookup = [HEDGING_MODELS.index(model) for model in entry.models]
        shares[np.ix_(mask, lookup)] = allocation_shares(
            outcomes.loc[mask, "block"].to_numpy(dtype=int), len(entry.models)
        )
    regression, entropy = fit_diversity_regression(outcomes, shares)
    outcomes["entropy"] = entropy
    outcomes["level"] = outcomes["composition"].map(
        {entry.label: len(entry.models) for entry in plan}
    )
    output.mkdir(parents=True, exist_ok=True)
    regression.to_csv(output / "diversity_regression.csv", index=False)
    outcomes.sort_values(["block", "liquidity", "composition"]).to_csv(
        output / "diversity_runs.csv", index=False
    )
    combinations_table.to_csv(output / "diversity_combinations.csv", index=False)
    levels_table.to_csv(output / "diversity_levels.csv", index=False)
    print(f"Wrote {len(outcomes):,} matched diversity runs to {output}.", flush=True)


def main() -> None:
    """Parse command-line options and run the combinatorial market study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--followup",
        type=Path,
        default=Path("assets/results/final_checks/robustness_runs.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("assets/results/final_checks")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse-runs", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not 1 <= args.workers <= DESIGN.blocks:
        parser.error(f"--workers must be between 1 and {DESIGN.blocks}")
    run_diversity(
        args.data, args.followup, args.output, args.workers, tuple(args.reuse_runs)
    )


if __name__ == "__main__":
    main()
