"""Exploratory diversity regressions with seed-block fixed effects (OpenAI Codex)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import t

from ..simulation.config import DESIGN, HEDGING_MODELS


def clustered_ols(
    values: np.ndarray, outcome: np.ndarray, blocks: np.ndarray, names: list[str]
) -> pd.DataFrame:
    """Fit within-block OLS with CR1 covariance clustered by independent seed.

    Args:
        values: One row of numeric regressors per run, without an intercept.
        outcome: Drawdown in basis points for each run.
        blocks: Independent seed ID for each run.
        names: Labels for the columns of the regression design.

    Returns:
        Coefficients and pointwise 95% confidence intervals.

    Raises:
        ValueError: If there are insufficient observations or the model is rank deficient.
    """
    clusters = np.unique(blocks)
    centered_x = values.copy()
    centered_y = outcome.copy()
    for block in clusters:
        selected = blocks == block
        centered_x[selected] -= values[selected].mean(axis=0)
        centered_y[selected] -= outcome[selected].mean()
    coefficients, _, rank, _ = np.linalg.lstsq(centered_x, centered_y, rcond=None)
    n, p = centered_x.shape
    g = len(clusters)
    if rank != p or g < 2 or n <= p + g:
        raise ValueError(
            "Clustered regression needs full rank and positive residual degrees of freedom."
        )
    residual = centered_y - centered_x @ coefficients
    bread = np.linalg.inv(centered_x.T @ centered_x)
    cluster_scores = np.stack(
        [
            centered_x[blocks == block].T @ residual[blocks == block]
            for block in clusters
        ]
    )
    correction = (g / (g - 1)) * ((n - 1) / (n - p - g))
    covariance = correction * bread @ (cluster_scores.T @ cluster_scores) @ bread
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    radius = t.ppf(1 - DESIGN.alpha / 2, g - 1) * standard_errors
    return pd.DataFrame(
        {
            "term": names,
            "coefficient_bp": coefficients,
            "cluster_se_bp": standard_errors,
            "ci_low_bp": coefficients - radius,
            "ci_high_bp": coefficients + radius,
            "seed_clusters": g,
            "runs": n,
        }
    )


def fit_diversity_regression(
    runs: pd.DataFrame, shares: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit entropy, liquidity, model-share, and pair-composition specifications.

    Args:
        runs: Matched run outcomes and their seed IDs.
        shares: Per-run model shares in the order of HEDGING_MODELS.

    Returns:
        The two fitted coefficient tables and Shannon entropy for each run.
    """
    entropy = -xlogy(shares, shares).sum(axis=1)
    log_depth = np.log(runs["liquidity"].to_numpy() / DESIGN.baseline)
    outcome = 10_000 * runs["drawdown"].to_numpy()
    blocks = runs["block"].to_numpy()
    included_shares = shares[:, :-1]
    core = np.column_stack(
        (
            entropy,
            entropy**2,
            log_depth,
            entropy * log_depth,
            entropy**2 * log_depth,
            included_shares,
            included_shares * log_depth[:, None],
        )
    )
    names = [
        "entropy",
        "entropy_squared",
        "log_liquidity",
        "entropy_x_log_liquidity",
        "entropy_squared_x_log_liquidity",
    ]
    names += [f"share[{model}]" for model in HEDGING_MODELS[:-1]]
    names += [f"share[{model}]_x_log_liquidity" for model in HEDGING_MODELS[:-1]]
    fit = clustered_ols(core, outcome, blocks, names).assign(
        specification="Model shares"
    )
    pairs = tuple(combinations(range(len(HEDGING_MODELS)), 2))
    pair_weights = np.column_stack(
        [shares[:, first] * shares[:, second] for first, second in pairs]
    )
    # Centering the pair terms removes their common association with the
    # number of active models. The final pair is the omitted reference.
    pair_weights -= pair_weights.mean(axis=1, keepdims=True)
    pair_names = [
        f"pair[{HEDGING_MODELS[i]} | {HEDGING_MODELS[j]}]" for i, j in pairs[:-1]
    ]
    expanded = clustered_ols(
        np.column_stack((core, pair_weights[:, :-1])),
        outcome,
        blocks,
        [*names, *pair_names],
    )
    expanded["specification"] = "Model shares and centered pairs"
    return pd.concat([fit, expanded], ignore_index=True), entropy
