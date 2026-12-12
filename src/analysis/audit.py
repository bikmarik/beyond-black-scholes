"""Independent pricing and ledger checks for the follow-up experiment (OpenAI Codex)."""

from dataclasses import astuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import poisson

from ..estimation.calibration import HESTON_BOUNDS, ParameterBounds, fit_options
from ..estimation.model_calibration import JUMP_BOUNDS, AdditionalModels, fit_bates
from ..models.options import Heston, Merton, black_scholes, mean_variance, merton
from ..simulation.config import (
    DT,
    FUNDAMENTALISTS,
    HEDGERS,
    MOMENTUM_TRADERS,
    TRADERS,
    Design,
)
from ..simulation.market import RunBlock

WIDER_HESTON: ParameterBounds = (HESTON_BOUNDS[0], (75.0, 1.50, 10.0, 0.95, 1.50))
WIDER_JUMPS: ParameterBounds = ((0.0, -0.45, 0.005), JUMP_BOUNDS[1])


def audit_merton(params: Merton) -> dict[str, float | int]:
    """Cross-check Merton's price, delta and forward against an independent Poisson formula.

    Args:
        params: Fitted risk-neutral diffusion and jump law.

    Returns:
        Maximum absolute errors on a grid covering calibrated strikes and maturities.

    Raises:
        AssertionError: If pricing, sensitivity or forward tolerances are exceeded.
    """
    spot = np.full((21, 7), 100.0)
    strike = 100 * np.exp(np.linspace(-0.25, 0.25, 21))[:, None]
    tau = np.array([14, 30, 60, 90, 130, 180, 240])[None, :] / 365
    jump = params.jumps
    n = np.arange(120)
    mean_multiplier = np.exp(jump.log_mean + 0.5 * jump.log_std**2)
    rate = (jump.intensity * tau)[..., None]
    integrated = params.variance * tau[..., None] + n * jump.log_std**2
    compensated = n * jump.log_mean - rate * (mean_multiplier - 1)
    d2 = (
        np.log(spot / strike)[..., None]
        + compensated
        - 0.5 * params.variance * tau[..., None]
    ) / np.sqrt(integrated)
    # Share-numeraire tilt changes the Poisson probabilities. The cash leg
    # retains the original risk-neutral arrival rate.
    asset_prob = np.sum(
        poisson.pmf(n, rate * mean_multiplier) * ndtr(d2 + np.sqrt(integrated)), axis=-1
    )
    cash_prob = np.sum(poisson.pmf(n, rate) * ndtr(d2), axis=-1)
    reference = spot * asset_prob - strike * cash_prob
    price, delta, gamma = merton(spot, strike, tau, params)
    bump = 0.002
    high, high_delta, _ = merton(spot + bump, strike, tau, params)
    low, low_delta, _ = merton(spot - bump, strike, tau, params)
    # A negligible strike reveals the compensated forward in the production pricer.
    low_strike = np.array(1e-7)
    forward = merton(spot, low_strike, tau, params)[0] + low_strike
    summary = {
        "grid_points": price.size,
        "max_price_error_usd_per_100_spot": float(np.max(np.abs(price - reference))),
        "max_delta_reference_error": float(np.max(np.abs(delta - asset_prob))),
        "max_delta_finite_difference_error": float(
            np.max(np.abs(delta - (high - low) / (2 * bump)))
        ),
        "max_gamma_finite_difference_error": float(
            np.max(np.abs(gamma - (high_delta - low_delta) / (2 * bump)))
        ),
        "max_forward_error_usd_per_100_spot": float(np.max(np.abs(forward - spot))),
    }
    np.testing.assert_allclose(price, reference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(delta, asset_prob, atol=1e-11, rtol=0)
    np.testing.assert_allclose(delta, (high - low) / (2 * bump), atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        gamma, (high_delta - low_delta) / (2 * bump), atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(forward, spot, atol=1e-10, rtol=0)
    return summary


def audit_bounds(
    quotes_path: Path,
    spot: pd.DataFrame,
    quotes: pd.DataFrame,
    heston: Heston,
    models: AdditionalModels,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-estimate Heston and Bates with wider limits while retaining frozen model inputs.

    Args:
        quotes_path: Raw snapshot used by the frozen Heston calibration.
        spot: Validated spot candles.
        quotes: Filtered quoted premiums with frozen fitted prices.
        heston: Frozen Heston parameters.
        models: Frozen Bates and Merton parameters.

    Returns:
        Parameter-bound table and fit-quality summary for both specifications.
    """
    heston_wide, heston_wide_quotes = fit_options(quotes_path, spot, WIDER_HESTON)
    tau = quotes["years"].to_numpy()
    log_m = quotes["log_forward_moneyness"].to_numpy()
    mid = quotes["mid_normalized"].to_numpy()
    net_mid = mid - np.where(quotes["type"].to_numpy() == "put", np.exp(-log_m) - 1, 0)
    bates_wide, jumps_wide, residual, _ = fit_bates(
        log_m,
        tau,
        net_mid,
        heston_wide.params,
        models.merton.jumps,
        WIDER_HESTON,
        WIDER_JUMPS,
    )
    bates_wide_val = mid + residual
    parameters, summaries = [], []
    for model, spec, variance, jumps, var_limits, jump_limits, prediction in (
        (
            "Heston",
            "Frozen",
            heston,
            None,
            HESTON_BOUNDS,
            JUMP_BOUNDS,
            quotes["model_normalized"],
        ),
        (
            "Heston",
            "Wider",
            heston_wide.params,
            None,
            WIDER_HESTON,
            WIDER_JUMPS,
            heston_wide_quotes["model_normalized"],
        ),
        (
            "Bates",
            "Frozen",
            models.bates,
            models.bates_jumps,
            HESTON_BOUNDS,
            JUMP_BOUNDS,
            quotes["bates_normalized"],
        ),
        (
            "Bates",
            "Wider",
            bates_wide,
            jumps_wide,
            WIDER_HESTON,
            WIDER_JUMPS,
            bates_wide_val,
        ),
    ):
        names: tuple[str, ...] = (
            "kappa",
            "theta",
            "vol_of_vol",
            "rho",
            "initial_variance",
        )
        values = astuple(variance)
        lower, upper = var_limits
        if jumps is not None:
            names += ("jump_intensity", "jump_log_mean", "jump_log_std")
            values += astuple(jumps)
            lower += jump_limits[0]
            upper += jump_limits[1]
        hits = 0
        for name, estimate, lo, hi in zip(names, values, lower, upper, strict=True):
            tol = 1e-5 * (hi - lo)
            status = (
                "lower"
                if abs(estimate - lo) <= tol
                else "upper"
                if abs(estimate - hi) <= tol
                else ""
            )
            hits += bool(status)
            parameters.append(
                {
                    "model": model,
                    "specification": spec,
                    "parameter": name,
                    "estimate": estimate,
                    "lower": lo,
                    "upper": hi,
                    "bound_hit": status,
                }
            )
        relative = np.asarray(prediction) - mid
        summaries.append(
            {
                "model": model,
                "specification": spec,
                "bound_hits": hits,
                "midpoint_rmse_bp": 10_000 * float(np.sqrt(np.mean(relative**2))),
                "weighted_rmse_bp": 10_000 * float(np.sqrt(np.mean(relative**2 / tau))),
                "feller_ratio": 2
                * variance.kappa
                * variance.theta
                / variance.vol_of_vol**2,
            }
        )
    return pd.DataFrame(parameters), pd.DataFrame(summaries)


def audit_ledger(
    block: RunBlock, heston: Heston, physical_variance: float, design: Design
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct cohort fees, signal correlations, and hedge errors from retained fills.

    Args:
        block: A baseline-depth block with an individual ledger.
        heston: Frozen Heston parameters used by the common mark.
        physical_variance: Physical variance used to scale the common mark.
        design: Shock and observation window, fee, and variance inputs.

    Returns:
        Effective fee by cohort and verification errors by market.

    Raises:
        AssertionError: If fee reconciliation or metric reconstruction fails.
    """
    tape = block.paths
    first = design.burn
    stop = first + design.window
    shock = slice(first, stop)
    lag = slice(first - 1, stop - 1)
    spot = tape["spot_usd"][first + 1 : stop + 1, :, None]
    previous_spot = tape["spot_usd"][first:stop, :, None]
    fills = tape["fills_btc"][shock].astype(float)
    trade_cash = tape["cash_usd"][shock] - tape["cash_usd"][lag]
    gross_usd = np.abs(fills) * spot
    charged = -trade_cash - fills * spot
    provider_btc_delta = tape["provider_btc"][shock] - tape["provider_btc"][lag]
    provider_cash_delta = tape["provider_cash"][shock] - tape["provider_cash"][lag]
    provider_fee = provider_cash_delta + provider_btc_delta * spot[..., 0]
    np.testing.assert_allclose(charged, design.fee * gross_usd, rtol=2e-4, atol=0.005)
    np.testing.assert_allclose(
        provider_fee, (design.fee * gross_usd).sum(axis=2), rtol=2e-7, atol=2e-5
    )

    strikes = tape["hedge_strike"]
    initial_spot = float(tape["spot_usd"][0, 0])
    signed_size = tape["hedge_contracts_btc"]
    is_put = tape["hedge_is_put"]
    tenor = tape["hedge_maturity_years"]
    marks_spot = tape["spot_usd"][first : stop + 1, :, None]
    expiry = tenor - np.arange(first, stop + 1)[:, None, None] * DT
    variance = np.maximum(
        tape["realized_variance"][first - 1 : stop, :, None], design.variance_floor
    )
    proxy_variance = mean_variance(
        expiry, heston.initial_variance * variance / physical_variance, heston
    )
    marks = black_scholes(marks_spot, strikes, expiry, proxy_variance)[0]
    position_marks = signed_size * (marks + is_put * (strikes - marks_spot))
    liability_pnl = np.diff(position_marks, axis=0)
    spot_move = spot - previous_spot
    stock_pnl = tape["holdings_btc"][lag, :, -HEDGERS:] * spot_move
    net = stock_pnl + liability_pnl - design.fee * gross_usd[:, :, -HEDGERS:]
    initial_variance = mean_variance(tenor, np.array(heston.initial_variance), heston)
    initial_delta = (
        black_scholes(np.array(initial_spot), strikes, tenor, initial_variance)[1]
        - is_put
    )
    net_static = (-signed_size * initial_delta) * spot_move + liability_pnl
    normalizer = -signed_size * initial_spot
    rms = 10_000 * np.sqrt(np.mean((net / normalizer) ** 2, axis=(0, 2)))
    rms_static = 10_000 * np.sqrt(np.mean((net_static / normalizer) ** 2, axis=(0, 2)))
    actual = pd.DataFrame(block.rows)
    np.testing.assert_allclose(rms, actual["hedge_rmse_bp"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(rms_static, actual["static_rmse_bp"], atol=1e-4, rtol=0)

    fee_rows, metric_rows = [], []
    for market, composition in enumerate(tape["composition"]):
        orders = tape["orders_btc"][shock, market, -HEDGERS:].astype(float)
        active = np.linalg.norm(orders - orders.mean(axis=0), axis=0) > 1e-12
        if active.sum() > 1:
            correlations = np.corrcoef(orders[:, active], rowvar=False)
            pairs = correlations[np.triu_indices(len(correlations), 1)]
            sync = float(pairs.sum() / (HEDGERS * (HEDGERS - 1) / 2))
        else:
            sync = 0.0
        np.testing.assert_allclose(
            sync, actual.loc[market, "synchronisation"], atol=1e-7, rtol=0
        )
        assert np.count_nonzero(~active) == actual.loc[market, "constant_order_series"]
        metric_rows.append(
            {
                "composition": composition,
                "brute_force_sync": sync,
                "synchronisation_abs_error": abs(
                    sync - actual.loc[market, "synchronisation"]
                ),
                "independent_hedge_rms_bp": rms[market],
                "hedge_rms_abs_error_bp": abs(
                    rms[market] - actual.loc[market, "hedge_rmse_bp"]
                ),
                "independent_static_rms_bp": rms_static[market],
                "static_rms_abs_error_bp": abs(
                    rms_static[market] - actual.loc[market, "static_rmse_bp"]
                ),
            }
        )
        cohorts = np.empty(TRADERS, dtype="U18")
        momentum_end = FUNDAMENTALISTS + MOMENTUM_TRADERS
        cohorts[:FUNDAMENTALISTS] = "Fundamentalist"
        cohorts[FUNDAMENTALISTS:momentum_end] = "Momentum"
        cohorts[momentum_end:-HEDGERS] = "Noise"
        cohorts[-HEDGERS:] = tape["hedge_model"][market]
        for cohort in np.unique(cohorts):
            members = cohorts == cohort
            volume = gross_usd[:, market, members].sum()
            if volume > 0:
                rate = 10_000 * charged[:, market, members].sum() / volume
                np.testing.assert_allclose(
                    rate, 10_000 * design.fee, atol=0.003, rtol=0
                )
                fee_rows.append(
                    {
                        "composition": composition,
                        "cohort": cohort,
                        "gross_usd": volume,
                        "fee_bp": rate,
                        "target_fee_bp": 10_000 * design.fee,
                    }
                )
    return pd.DataFrame(fee_rows), pd.DataFrame(metric_rows)
