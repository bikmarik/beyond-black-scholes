"""Render the final robustness and diversification research figures (OpenAI Codex)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

from .figures import PALETTE, heading, save, setup
from .simulation.config import ALL_MODEL_MIX, DESIGN, HEDGING_MODELS

MIX_COLOR = "#8b2864"


def calibration_bounds_figure(fits: pd.DataFrame, output: Path) -> None:
    """Plot how wider bounds change midpoint fits and the Feller ratio.

    Args:
        fits: Frozen and wider-bound calibration summaries.
        output: Folder for PNG and SVG versions.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.7))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.74, bottom=0.20, wspace=0.33)
    heading(
        fig,
        "Pricing fits remain sensitive to parameter bounds",
        "Heston and Bates refits to the same 144 Deribit quotes",
        "Source: Deribit snapshot. The wider fits are diagnostic.",
    )
    for ax, metric, ylabel, title in (
        (
            axes[0],
            "midpoint_rmse_bp",
            "Midpoint RMSE (bp of forward)",
            "Option price fit",
        ),
        (axes[1], "feller_ratio", "2κθ / ξ²", "Variance boundary diagnostic"),
    ):
        for index, model in enumerate(("Heston", "Bates")):
            values = fits[fits["model"] == model].set_index("specification")
            for offset, spec, alpha in ((-0.15, "Frozen", 1.0), (0.15, "Wider", 0.53)):
                value = values.loc[spec, metric]
                ax.bar(
                    index + offset,
                    value,
                    width=0.24,
                    color=PALETTE[model],
                    alpha=alpha,
                    label=spec if index == 0 else None,
                )
                ax.text(
                    index + offset,
                    value,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    size=8,
                )
        ax.set_xticks([0, 1], ["Heston", "Bates"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y")
        if metric == "feller_ratio":
            ax.axhline(1, color="#778899", linewidth=1, linestyle="--")
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, 26)
            ax.legend(loc="upper right", ncols=2, fontsize=9)
    save(fig, output, "calibration_bounds")


def gamma_figure(summary: pd.DataFrame, output: Path) -> None:
    """Compare live gamma against gamma recomputed at the common BS state.

    Args:
        summary: Model gamma means at each depth and on the two states.
        output: Folder for PNG and SVG versions.
    """
    data = summary[summary["liquidity"] == DESIGN.baseline].set_index("composition")
    labels = (*HEDGING_MODELS, "Mixed", ALL_MODEL_MIX)
    data = data.loc[list(labels)]
    observed = -data["gamma_live_btc_per_pct_mean"].to_numpy()
    common = -data["gamma_common_btc_per_pct_mean"].to_numpy()
    y = np.arange(len(labels))
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 6), sharey=True, gridspec_kw={"width_ratios": [1.22, 1]}
    )
    fig.subplots_adjust(left=0.16, right=0.96, top=0.76, bottom=0.17, wspace=0.31)
    heading(
        fig,
        "Short gamma across models and market states",
        "Immediately before the shock at baseline depth  •  Average of 50 matched blocks",
        "Source: BTC simulation. A common state uses BS spot, EWMA and filtered GARCH forecasts.",
    )
    axes[0].hlines(
        y, np.minimum(observed, common), np.maximum(observed, common), color="#9aabbb"
    )
    axes[0].scatter(observed, y, label="Own market state", color="#285d86", s=32)
    axes[0].scatter(
        common, y, label="Common BS state", color="#a04d29", marker="D", s=26
    )
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.49, -0.15), ncols=2, fontsize=8
    )
    axes[0].set_xlabel("Magnitude (BTC of delta per 1% price move)")
    axes[0].set_title("Short gamma magnitude")
    axes[1].barh(y, observed - common, height=0.56, color="#47828f")
    axes[1].axvline(0, color="#778899", linewidth=1, linestyle="--")
    axes[1].set_xlabel("Own state minus common state (BTC per 1%)")
    axes[1].set_title("Change under own market state")
    axes[1].tick_params(axis="y", left=False)
    for ax in axes:
        ax.grid(axis="x")
    save(fig, output, "gamma_exposure")


def cap_figure(summary: pd.DataFrame, output: Path) -> None:
    """Show cap-binding rates and drawdown sensitivity at baseline liquidity.

    Args:
        summary: Cap-level drawdown and cap hit rates by arm.
        output: Folder for PNG and SVG versions.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.75, bottom=0.22, wspace=0.38)
    heading(
        fig,
        "The return cap changes the simulated shock response",
        "Five return caps at baseline liquidity  •  50 matched seed blocks per arm",
        "Source: BTC simulation. A cap binds when submitted imbalance exceeds provider capacity.",
    )
    shown = ("BS", "Mixed", "Heston", "Merton", ALL_MODEL_MIX)
    for label in shown:
        rows = summary.loc[summary["composition"] == label].sort_values("return_cap")
        color = PALETTE[label] if label != ALL_MODEL_MIX else MIX_COLOR
        linestyle = "--" if label == ALL_MODEL_MIX else "-"
        axes[0].plot(
            rows["return_cap"] * 100,
            rows["drawdown"],
            linestyle=linestyle,
            marker="o",
            color=color,
            label=label,
            linewidth=1.6,
        )
        axes[1].plot(
            rows["return_cap"] * 100,
            rows["shock_window_hit_pct"],
            linestyle=linestyle,
            marker="o",
            color=color,
            linewidth=1.6,
        )
        axes[2].plot(
            rows["return_cap"] * 100,
            rows["post_burn_hit_pct"],
            linestyle=linestyle,
            marker="o",
            color=color,
            linewidth=1.6,
        )
    for ax in axes:
        ax.axvline(
            100 * DESIGN.return_band, color="#8798aa", linestyle=":", linewidth=1
        )
        ax.set_xticks(sorted(summary["return_cap"].unique() * 100))
        ax.set_xlabel("Absolute log-return cap (%)")
        ax.grid(axis="y")
    axes[0].set_title("Mean 72-hour drawdown")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title("Capped hours in the 72-hour window")
    axes[1].yaxis.set_major_formatter(PercentFormatter(100))
    axes[2].set_title("Capped hours after burn-in")
    axes[2].yaxis.set_major_formatter(PercentFormatter(100))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.075), ncols=5
    )
    save(fig, output, "return_cap_sensitivity")


def mixed_figure(comparisons: pd.DataFrame, output: Path) -> None:
    """Plot exploratory seven-model drawdown differences in matched blocks.

    Args:
        comparisons: Paired estimates versus the existing benchmarks.
        output: Folder for PNG and SVG versions.
    """
    drawdown = comparisons[comparisons["metric"] == "drawdown"]
    base = drawdown[drawdown["liquidity"] == DESIGN.baseline].set_index("benchmark")
    labels = (*HEDGING_MODELS, "Mixed", "Mean single-model arm")
    base = base.loc[list(labels)]
    fig, axes = plt.subplots(
        1, 2, figsize=(11.9, 5.9), gridspec_kw={"width_ratios": [1, 1.16]}
    )
    fig.subplots_adjust(left=0.19, right=0.97, top=0.77, bottom=0.17, wspace=0.37)
    heading(
        fig,
        "Seven-model mix against matched benchmarks",
        "Ten hedgers per model  •  50 matched seed blocks  •  Exploratory comparisons",
        "Source: BTC simulation. Negative drawdown differences favor the seven-model mix.",
    )
    left, right = axes
    y = np.arange(len(labels))
    effect = base["effect"].to_numpy()
    left.errorbar(
        effect,
        y,
        xerr=[effect - base["ci_low"], base["ci_high"] - effect],
        fmt="o",
        color=MIX_COLOR,
        capsize=3,
        linewidth=1.5,
        markersize=4,
    )
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.set_title("At baseline liquidity")
    left.set_xlabel("Mixed seven minus benchmark (bp)")
    for name, color in (
        ("BS", "#285d86"),
        ("Mixed", "#673ab1"),
        ("Mean single-model arm", "#147d67"),
    ):
        rows = drawdown[drawdown["benchmark"] == name].sort_values("liquidity")
        x = rows["liquidity"].to_numpy()
        right.plot(
            x,
            rows["effect"],
            "o-",
            color=color,
            markersize=4,
            linewidth=1.7,
            label=name,
        )
        right.fill_between(x, rows["ci_low"], rows["ci_high"], color=color, alpha=0.15)
    for ax in axes:
        ax.grid()
    left.axvline(0, color="#778899", linewidth=1, linestyle="--")
    right.axhline(0, color="#778899", linewidth=1, linestyle="--")
    right.set_xticks(DESIGN.liquidity)
    right.set_title("Across all five liquidity settings")
    right.set_ylabel("Mixed seven minus benchmark (bp)")
    right.set_xlabel("Liquidity multiplier")
    right.legend(fontsize=8, loc="best")
    save(fig, output, "mixed_seven")


def diversity_figure(
    combinations: pd.DataFrame, levels: pd.DataFrame, output: Path
) -> None:
    """Plot variation across combinations and paired diversity-level averages.

    Args:
        combinations: Mixture-specific effects against weighted homogeneous arms.
        levels: Block-pooled effects for each diversity level.
        output: Folder for PNG and SVG versions.
    """
    drawdown = combinations[combinations["metric"] == "drawdown"]
    baseline = drawdown[drawdown["liquidity"] == DESIGN.baseline]
    pooled = levels[levels["metric"] == "drawdown"]
    colors = {
        2: "#28638d",
        3: "#18826a",
        4: "#587d34",
        5: "#ac502b",
        6: "#a16b20",
        7: MIX_COLOR,
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.7))
    fig.subplots_adjust(left=0.105, right=0.96, top=0.77, bottom=0.19, wspace=0.32)
    heading(
        fig,
        "Drawdown effects vary across equally diverse markets",
        "Each mix is matched to the same constituent models in homogeneous markets",
        "Source: BTC simulation. Negative values favor mixing. Intervals use 50 paired seed blocks.",
    )
    left, right = axes
    jitter = np.random.default_rng(42)
    for level, color in colors.items():
        rows = baseline[baseline["level"] == level]
        left.scatter(
            level + jitter.uniform(-0.15, 0.15, size=len(rows)),
            rows["effect"],
            s=27,
            color=color,
            alpha=0.42,
            linewidths=0,
        )
        proposed = rows[rows["proposed"]]
        left.scatter(
            proposed["level"],
            proposed["effect"],
            marker="D",
            s=48,
            facecolor="white",
            edgecolor=color,
            linewidths=1.5,
            zorder=4,
        )
        curve = pooled[pooled["level"] == level].sort_values("liquidity")
        x = curve["liquidity"].to_numpy()
        right.plot(
            x, curve["effect"], "o-", color=color, label=f"{level} models", markersize=4
        )
        right.fill_between(
            x, curve["ci_low"], curve["ci_high"], color=color, alpha=0.12
        )
    left.set_title("Individual combinations at baseline depth")
    left.set_xticks(
        list(colors),
        [f"{n}\n({int((baseline['level'] == n).sum())} mixes)" for n in colors],
    )
    left.set_xlabel("Number of models in the mixed market")
    left.text(
        0.02,
        0.04,
        "Diamonds mark the proposed combinations.",
        transform=left.transAxes,
        fontsize=8.5,
        color="#405367",
    )
    right.set_title("Average effect by diversity level")
    right.set_xticks(DESIGN.liquidity)
    right.set_xlabel("Liquidity multiplier")
    right.legend(ncols=2, loc="best", fontsize=8.5)
    for ax in axes:
        ax.axhline(0, color="#778899", linewidth=1, linestyle="--")
        ax.set_ylabel("Mix minus weighted homogeneous drawdown (bp)", size=9)
        ax.grid(axis="y")
    save(fig, output, "diversity_levels")


def paired_models_figure(combinations: pd.DataFrame, output: Path) -> None:
    """Plot all 21 pair markets against their two constituent homogeneous markets.

    Args:
        combinations: Mixture-specific estimates from the full subset panel.
        output: Folder for PNG and SVG versions.
    """
    pairs = combinations[
        (combinations["level"] == 2)
        & (combinations["metric"] == "drawdown")
        & (combinations["liquidity"] == DESIGN.baseline)
    ]
    n = len(HEDGING_MODELS)
    matrix = np.full((n, n), np.nan)
    for row in pairs.itertuples(index=False):
        first, second = row.models.split(" | ")
        i, j = sorted((HEDGING_MODELS.index(first), HEDGING_MODELS.index(second)))
        matrix[i, j] = row.effect
    fig, ax = plt.subplots(figsize=(9.1, 6.7))
    fig.subplots_adjust(left=0.16, right=0.91, top=0.80, bottom=0.19)
    heading(
        fig,
        "Drawdown effects across model pairs",
        "All 21 two-model markets at the baseline depth  •  50 matched seed blocks",
        "Source: BTC simulation. Values are differences from the mean of the two single-model markets.",
    )
    finite = matrix[np.isfinite(matrix)]
    limit = max(abs(finite.min()), abs(finite.max()), 1)
    image = ax.imshow(
        matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    )
    labels = [model.replace("BS + ", "") for model in HEDGING_MODELS]
    ax.set_xticks(np.arange(n), labels, rotation=27, ha="right")
    ax.set_yticks(np.arange(n), labels)
    for i, j in zip(*np.where(np.isfinite(matrix)), strict=True):
        value = matrix[i, j]
        label = "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
        ax.text(
            j,
            i,
            label,
            va="center",
            ha="center",
            color="white" if abs(value) > 0.65 * limit else "#152438",
            size=9,
        )
    fig.colorbar(image, ax=ax, label="Drawdown difference (bp)", shrink=0.89)
    save(fig, output, "pairwise_diversity")


def render(results: Path, output: Path) -> None:
    """Read the computed research tables and save the final figures.

    Args:
        results: Folder containing the audit tables.
        output: Folder for PNG and SVG versions.
    """
    output.mkdir(parents=True, exist_ok=True)
    setup()
    calibration_bounds_figure(
        pd.read_csv(results / "calibration_bound_fits.csv"), output
    )
    gamma_figure(pd.read_csv(results / "gamma.csv"), output)
    cap_figure(pd.read_csv(results / "return_cap.csv"), output)
    mixed_figure(pd.read_csv(results / "mixed_seven.csv"), output)
    combinations = pd.read_csv(results / "diversity_combinations.csv")
    diversity_figure(
        combinations, pd.read_csv(results / "diversity_levels.csv"), output
    )
    paired_models_figure(combinations, output)


def main() -> None:
    """Parse paths and render the final research figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("assets/results/final_checks")
    )
    parser.add_argument("--output", type=Path, default=Path("assets/figures"))
    args = parser.parse_args()
    render(args.results, args.output)


if __name__ == "__main__":
    main()
