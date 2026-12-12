"""Replication-level contrasts, tests, and confidence intervals (OpenAI Codex)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..simulation.config import DESIGN, MODEL_FAMILIES, Design


@dataclass(frozen=True)
class TestResult:
    """Return one signed block-level mean effect and diagnostics in original outcome units."""

    n: int
    effect: float
    ci_low: float
    ci_high: float
    statistic: float
    pvalue: float
    method: str
    skewness: float
    max_centered_sd: float


def paired_mean(
    differences: np.ndarray,
    alternative: str,
    seed: int,
    design: Design = DESIGN,
    force_bootstrap: bool = False,
) -> TestResult:
    """Test a signed mean using paired t inference or a studentized block bootstrap."""
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError(
            "A contrast needs at least three finite independent block values."
        )
    if alternative not in ("less", "greater"):
        raise ValueError("Use a one-sided alternative of less or greater.")
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    direction = -1 if alternative == "less" else 1
    if np.ptp(x) <= 1e-14:
        signed = direction * mean > 1e-14
        statistic = np.sign(mean) * np.inf if abs(mean) > 1e-14 else 0
        pvalue = 1 / (design.bootstrap_draws + 1) if signed else 1.0
        return TestResult(n, mean, mean, mean, statistic, pvalue, "degenerate", 0, 0)
    se = sd / np.sqrt(n)
    statistic = mean / se
    skewness = float(stats.skew(x, bias=False))
    peak = float(np.max(np.abs(x - mean)) / sd)
    if (
        force_bootstrap
        or abs(skewness) > design.skew_limit
        or peak > design.outlier_limit
    ):
        rng = np.random.default_rng(seed)
        resamples = rng.choice(x - mean, size=(design.bootstrap_draws, n))
        estimates = resamples.mean(axis=1)
        stderrs = resamples.std(axis=1, ddof=1) / np.sqrt(n)
        t_star = np.divide(
            estimates, stderrs, out=np.zeros_like(estimates), where=stderrs > 0
        )
        degenerate = (stderrs == 0) & (estimates != 0)
        t_star[degenerate] = np.sign(estimates[degenerate]) * np.inf
        lower, upper = np.quantile(t_star, [design.alpha / 2, 1 - design.alpha / 2])
        low, high = mean - upper * se, mean - lower * se
        pvalue = (1 + (direction * t_star >= direction * statistic).sum()) / (
            len(t_star) + 1
        )
        method = "studentized block bootstrap"
    else:
        radius = stats.t.ppf(1 - design.alpha / 2, n - 1) * se
        low, high = mean - radius, mean + radius
        pvalue = stats.t.sf(direction * statistic, n - 1)
        method = "paired t"
    return TestResult(
        n,
        mean,
        float(low),
        float(high),
        float(statistic),
        float(pvalue),
        method,
        skewness,
        peak,
    )


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Return Holm-adjusted p-values in the original hypothesis order."""
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(
        1,
        np.maximum.accumulate(
            (len(pvalues) - np.arange(len(pvalues))) * pvalues[order]
        ),
    )
    return adjusted


def analyse(
    runs: pd.DataFrame, design: Design = DESIGN
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build confirmatory hypothesis, component, and liquidity sensitivity tables."""
    from dataclasses import asdict

    metric = runs.pivot(
        index="block", columns=["liquidity", "composition"], values="drawdown"
    )
    sync = runs.pivot(
        index="block", columns=["liquidity", "composition"], values="synchronisation"
    )
    if (
        len(metric) != design.blocks
        or metric.isna().any().any()
        or sync.isna().any().any()
    ):
        raise ValueError(
            "Every independent block must have all markets and finite outcomes."
        )
    components = []
    sensitivity = []
    for liquidity in design.liquidity:
        for comparison, seed in (("BS", 31), ("Heston", 37)):
            delta = metric[liquidity]["Mixed"] - metric[liquidity][comparison]
            row = {
                "liquidity": liquidity,
                "contrast": f"Mixed − {comparison}",
                **asdict(
                    paired_mean(delta.to_numpy(), "less", design.seed + seed, design)
                ),
            }
            sensitivity.append(row)
            if liquidity == design.baseline:
                components.append({"hypothesis": "H1", **row})
    for comparison, seed in (("BS", 41), ("Heston", 43)):
        delta = sync[design.baseline]["Mixed"] - sync[design.baseline][comparison]
        components.append(
            {
                "hypothesis": "H2",
                "liquidity": design.baseline,
                "contrast": f"Mixed − {comparison}",
                **asdict(
                    paired_mean(delta.to_numpy(), "less", design.seed + seed, design)
                ),
            }
        )
    low = metric[min(design.liquidity)]
    high = metric[max(design.liquidity)]
    contrast = (low["BS"] + low["Heston"] - high["BS"] - high["Heston"]) / 2
    contrast += high["Mixed"] - low["Mixed"]
    components.append(
        {
            "hypothesis": "H3",
            "liquidity": np.nan,
            "contrast": "Homogeneous-average benefit, low − high",
            **asdict(
                paired_mean(
                    contrast.to_numpy(), "greater", design.seed + 47, design, True
                )
            ),
        }
    )
    detail = pd.DataFrame(components)
    overall = (
        detail.groupby("hypothesis", sort=True)["pvalue"].max().to_frame().reset_index()
    )
    overall["pvalue_holm"] = holm(overall["pvalue"].to_numpy())
    overall["reject"] = overall["pvalue_holm"] <= design.alpha
    sens = pd.DataFrame(sensitivity)
    sens["intersection_union_p"] = sens.groupby("liquidity")["pvalue"].transform("max")
    return overall, detail, sens


def model_diagnostics(runs: pd.DataFrame, design: Design = DESIGN) -> pd.DataFrame:
    """Summarize exploratory model-minus-BS effects with pointwise 95% intervals.

    Args:
        runs: Outcomes with every pricing model matched to BS by seed and depth.
        design: Depths, interval settings, and analysis seed.

    Returns:
        Paired drawdown and hedge P&L RMS effects in basis points by model and depth.
    """
    families = {
        model: family for family, members in MODEL_FAMILIES for model in members
    }
    paired = runs.loc[runs["composition"].isin(families)].pivot(
        index="block",
        columns=["liquidity", "composition"],
        values=["drawdown", "hedge_rmse_bp"],
    )
    rows = []
    for metric, scale in (("drawdown", 10_000), ("hedge_rmse_bp", 1)):
        for liquidity in design.liquidity:
            cell = paired[metric][liquidity]
            for model, family in families.items():
                if model == "BS":
                    continue
                differences = scale * (cell[model] - cell["BS"]).to_numpy()
                result = paired_mean(differences, "less", design.seed + 53, design)
                rows.append(
                    {
                        "model": model,
                        "family": family,
                        "liquidity": liquidity,
                        "metric": metric,
                        "n": result.n,
                        "effect_bp": result.effect,
                        "ci_low_bp": result.ci_low,
                        "ci_high_bp": result.ci_high,
                        "interval_method": result.method,
                    }
                )
    return pd.DataFrame(rows)
