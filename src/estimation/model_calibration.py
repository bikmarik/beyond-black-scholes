"""Fit additional jump, volatility forecasting, and correction models (OpenAI Codex)."""

from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, least_squares, minimize, minimize_scalar

from ..models.forecasts import Garch, PriceCorrection, corrected_bs, correction_experts
from ..models.options import Heston, HestonFourier, Jumps, Merton, black_scholes, merton
from ..simulation.config import DESIGN
from .calibration import HESTON_BOUNDS, SPLIT, ParameterBounds

JUMP_BOUNDS: ParameterBounds = ((0.0, -0.45, 0.02), (15.0, 0.45, 0.55))


@dataclass(frozen=True)
class AdditionalModels:
    """Hold fitted parameters for the extended market.

    Attributes:
        merton: Constant diffusion and independent jump parameters.
        bates: Stochastic variance diffusion parameters.
        bates_jumps: Independent jumps paired with the Bates diffusion.
        garch: Spot-return volatility forecast coefficients.
        ml: Convex residual pricing correction and its BS anchor.
    """

    merton: Merton
    bates: Heston
    bates_jumps: Jumps
    garch: Garch
    ml: PriceCorrection


def fit_garch(spot: pd.DataFrame) -> tuple[Garch, dict[str, float | int]]:
    """Fit Gaussian GARCH(1,1) by QMLE and score forecasts against EWMA.

    Args:
        spot: Validated hourly spot closes spanning training and holdout.

    Returns:
        Stationary hourly parameters and holdout forecast loss summaries.

    Raises:
        RuntimeError: If every optimizer start fails.
    """
    returns = np.log(spot["close"]).diff().dropna()
    train = returns.loc[returns.index < SPLIT].to_numpy() * 100
    holdout = returns.loc[returns.index >= SPLIT].to_numpy()
    variance = float(np.mean(train**2))
    bounds = ((0.1 * variance, 5 * variance), (0.01, 0.9997), (0.001, 0.999))

    def unpack(values: np.ndarray) -> Garch:
        """Map unconditional variance, persistence and ARCH share to stationary coefficients."""
        level, persistence, arch_share = values
        return Garch(
            float(level * (1 - persistence)),
            float(persistence * arch_share),
            float(persistence * (1 - arch_share)),
        )

    def objective(values: np.ndarray) -> float:
        """Return the scaled one-hour Gaussian quasi-negative-log-likelihood."""
        path = unpack(values).forecast_path(train, variance)
        return float(np.mean(np.log(path) + train**2 / path))

    fits = [
        minimize(
            objective, [variance, persistence, 0.1], method="L-BFGS-B", bounds=bounds
        )
        for persistence in (0.70, 0.95, 0.99)
    ]
    successes = [fit for fit in fits if fit.success]
    if not successes:
        raise RuntimeError("The GARCH QMLE failed to converge.")
    fitted = unpack(min(successes, key=lambda fit: fit.fun).x)
    garch = Garch(fitted.omega / 10_000, fitted.alpha, fitted.beta)
    train_decimal = train / 100
    path = garch.forecast_path(train_decimal, variance / 10_000)
    initial = float(garch.update(path[-1], train_decimal[-1]))
    forecast = garch.forecast_path(holdout, initial)

    coeff = 1 - np.exp2(-1 / DESIGN.bs_ewma_half_life)
    ewma = Garch(0.0, float(coeff), float(1 - coeff))
    ewma_train = ewma.forecast_path(train_decimal, variance / 10_000)
    ewma_initial = float(ewma.update(ewma_train[-1], train_decimal[-1]))
    ewma_holdout = ewma.forecast_path(holdout, ewma_initial)
    return garch, {
        "train_observations": len(train),
        "holdout_observations": len(holdout),
        "garch_holdout_qlike": float(np.mean(np.log(forecast) + holdout**2 / forecast)),
        "ewma_holdout_qlike": float(
            np.mean(np.log(ewma_holdout) + holdout**2 / ewma_holdout)
        ),
    }


def fit_correction(
    log_m: np.ndarray,
    tau: np.ndarray,
    calls: np.ndarray,
) -> PriceCorrection:
    """Learn a ridge-regularized option-price correction around a fitted BS baseline.

    Args:
        log_m: Log forward divided by strike for each quote.
        tau: Years to expiry.
        calls: Observed call-equivalent midpoint divided by forward.

    Returns:
        Fitted BS variance and nonnegative expert weights summing to one.

    Raises:
        RuntimeError: If the BS anchor or correction optimization fails.
    """
    # The first expert is BS. A convex combination of the expert prices equals
    # BS plus a weighted combination of expert-minus-BS price residuals.
    strike = np.exp(-log_m)
    spot = np.ones_like(strike)
    scale = 100 / np.sqrt(tau)

    def variance_objective(variance: float) -> float:
        """Return weighted BS price error for a given calibration variance."""
        prices = black_scholes(spot, strike, tau, np.array(variance))[0]
        return float(np.mean((scale * (prices - calls)) ** 2))

    base = minimize_scalar(variance_objective, bounds=(0.04, 1.50), method="bounded")
    if not base.success:
        raise RuntimeError("The BS anchor fit failed to converge.")
    base_variance = float(base.x)
    experts, _, _ = correction_experts(spot, strike, tau, np.array(base_variance))
    target = scale * (calls - experts[:, 0])
    residuals = scale[:, None] * (experts - experts[:, :1])
    prior = np.zeros(experts.shape[1])
    prior[0] = 1.0

    def residual_objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the residual-learning loss and its analytic gradient."""
        errors = residuals @ weights - target
        shrinkage = weights - prior
        loss = np.mean(errors**2) + 0.05 * np.dot(shrinkage, shrinkage)
        grad = 2 * residuals.T @ errors / len(errors) + 0.10 * shrinkage
        return float(loss), grad

    fitted = minimize(
        residual_objective,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(prior),
        constraints=[LinearConstraint(np.ones((1, len(prior))), 1.0, 1.0)],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not fitted.success:
        raise RuntimeError(f"The BS + ML price correction failed: {fitted.message}")
    weights = np.where(fitted.x > 1e-10, fitted.x, 0)
    return PriceCorrection(base_variance, tuple((weights / weights.sum()).tolist()))


def fit_merton(
    strike: np.ndarray, tau: np.ndarray, call_mid: np.ndarray
) -> tuple[Merton, np.ndarray, bool]:
    """Fit the Merton risk-neutral model by bounded weighted least squares.

    Args:
        strike: Strike divided by forward for each quote.
        tau: Years to expiry.
        call_mid: Observed call-equivalent midpoint divided by forward.

    Returns:
        Fitted parameters, fitted-minus-market normalized call prices, and a bound flag.

    Raises:
        RuntimeError: If every optimizer start fails.
    """
    unit = np.ones_like(strike)
    scale = 10_000 / np.sqrt(tau)

    def merton_residual(values: np.ndarray) -> np.ndarray:
        """Return weighted midpoint errors under constant diffusion variance and jumps."""
        params = Merton(float(values[0]), Jumps(*map(float, values[1:])))
        return scale * (merton(unit, strike, tau, params)[0] - call_mid)

    merton_fits = [
        least_squares(
            merton_residual,
            start,
            bounds=([0.025, *JUMP_BOUNDS[0]], [1.50, *JUMP_BOUNDS[1]]),
            max_nfev=300,
        )
        for start in (
            [0.25, 1.5, -0.10, 0.18],
            [0.35, 4.0, 0.12, 0.12],
            [0.20, 7.0, 0.0, 0.25],
        )
    ]
    eligible = [fit for fit in merton_fits if fit.success]
    if not eligible:
        raise RuntimeError("The Merton risk-neutral fit failed to converge.")
    best_merton = min(eligible, key=lambda fit: fit.cost)
    merton_params = Merton(
        float(best_merton.x[0]), Jumps(*map(float, best_merton.x[1:]))
    )
    return merton_params, best_merton.fun / scale, bool(np.any(best_merton.active_mask))


def fit_bates(
    m: np.ndarray,
    tau: np.ndarray,
    call_mid: np.ndarray,
    heston: Heston,
    merton_jumps: Jumps,
    variance_bounds: ParameterBounds = HESTON_BOUNDS,
    jump_bounds: ParameterBounds = JUMP_BOUNDS,
) -> tuple[Heston, Jumps, np.ndarray, bool]:
    """Fit the Bates risk-neutral model by bounded weighted least squares.

    Args:
        m: Log forward divided by strike for each quote.
        tau: Years to expiry.
        call_mid: Observed call-equivalent midpoint divided by forward.
        heston: Previously fitted stochastic variance used as a starting point.
        merton_jumps: Previously fitted jumps used as one starting point.
        variance_bounds: Lower and upper bounds on stochastic-variance parameters.
        jump_bounds: Lower and upper bounds on Poisson jump parameters.

    Returns:
        Fitted diffusion and jump parameters, normalized price errors, and a bound flag.

    Raises:
        RuntimeError: If every optimizer start fails.
    """
    scale = 10_000 / np.sqrt(tau)
    heston_values = [
        heston.kappa,
        heston.theta,
        heston.vol_of_vol,
        heston.rho,
        heston.initial_variance,
    ]
    bates_lo = [*variance_bounds[0], *jump_bounds[0]]
    bates_hi = [*variance_bounds[1], *jump_bounds[1]]
    fourier = HestonFourier()

    def bates_residual(values: np.ndarray) -> np.ndarray:
        """Return weighted midpoint errors under stochastic variance and independent jumps."""
        params = Heston(*map(float, values[:5]))
        fourier.jumps = Jumps(*map(float, values[5:]))
        values = fourier.evaluate(
            m, tau, np.full_like(m, params.initial_variance), params
        )[0]
        return scale * (values - call_mid)

    bates_starts = (
        [*heston_values, 0.01, 0.0, 0.12],
        [*heston_values, *astuple(merton_jumps)],
        [4.0, 0.28, 1.5, 0.1, 0.23, 3.0, 0.08, 0.18],
        [12.0, 0.31, 2.4, -0.25, 0.15, 5.0, -0.05, 0.25],
    )
    bates_fits = [
        least_squares(bates_residual, start, bounds=(bates_lo, bates_hi), max_nfev=300)
        for start in bates_starts
    ]
    eligible_bates = [fit for fit in bates_fits if fit.success]
    if not eligible_bates:
        raise RuntimeError("The Bates risk-neutral fit failed to converge.")
    best_bates = min(eligible_bates, key=lambda fit: fit.cost)
    bates = Heston(*map(float, best_bates.x[:5]))
    bates_jumps = Jumps(*map(float, best_bates.x[5:]))
    return (
        bates,
        bates_jumps,
        best_bates.fun / scale,
        bool(np.any(best_bates.active_mask)),
    )


def calibrate_additional(
    spot_data: pd.DataFrame,
    quotes: pd.DataFrame,
    heston: Heston,
) -> tuple[AdditionalModels, pd.DataFrame, dict[str, dict[str, float | int | bool]]]:
    """Fit the four additional models and evaluate their calibration diagnostics.

    Args:
        spot_data: Validated hourly spot candles spanning train and holdout windows.
        quotes: Filtered OTM option quotes with forward-normalized midpoints and spreads.
        heston: Calibrated Heston parameters used to seed Bates.

    Returns:
        Fitted model parameters, quotes with fitted values, and scoring summaries.
    """
    tau = quotes["years"].to_numpy()
    m = quotes["log_forward_moneyness"].to_numpy()
    strike = np.exp(-m)
    unit = np.ones_like(strike)
    parity = np.where(quotes["type"].to_numpy() == "put", strike - 1, 0)
    mid = quotes["mid_normalized"].to_numpy()
    lower_quote = quotes["bid_normalized"].to_numpy()
    upper_quote = quotes["ask_normalized"].to_numpy()
    call_mid = mid - parity

    merton_params, merton_errors, merton_at_bound = fit_merton(strike, tau, call_mid)
    bates, bates_jumps, bates_errors, bates_at_bound = fit_bates(
        m, tau, call_mid, heston, merton_params.jumps
    )

    ml = fit_correction(m, tau, call_mid)
    fitted_bs = black_scholes(unit, strike, tau, np.array(ml.variance))[0] + parity
    fitted_ml = corrected_bs(unit, strike, tau, np.array(ml.variance), ml)[0] + parity
    fitted_merton = mid + merton_errors
    fitted_bates = mid + bates_errors
    expiry = quotes["expiration"].to_numpy()
    cv_bs = np.empty_like(mid)
    cv_ml = np.empty_like(mid)
    for date in np.unique(expiry):
        holdout = expiry == date
        train = ~holdout
        fold_correction = fit_correction(m[train], tau[train], call_mid[train])
        args = (
            unit[holdout],
            strike[holdout],
            tau[holdout],
            np.array(fold_correction.variance),
        )
        cv_bs[holdout] = black_scholes(*args)[0] + parity[holdout]
        cv_ml[holdout] = corrected_bs(*args, fold_correction)[0] + parity[holdout]

    diagnostics = {}
    predicted = quotes.assign(
        bs_normalized=fitted_bs,
        ml_normalized=fitted_ml,
        merton_normalized=fitted_merton,
        bates_normalized=fitted_bates,
        bs_leave_expiry_out=cv_bs,
        ml_leave_expiry_out=cv_ml,
    )
    for model, fit in (
        ("bs", fitted_bs),
        ("ml", fitted_ml),
        ("merton", fitted_merton),
        ("bates", fitted_bates),
    ):
        diagnostics[model] = {
            "midpoint_rmse_bp": float(np.sqrt(np.mean((fit - mid) ** 2)) * 10_000),
            "midpoint_inside_spread": float(
                np.mean((fit >= lower_quote) & (fit <= upper_quote))
            ),
        }
    for model, fit in (("bs", cv_bs), ("ml", cv_ml)):
        diagnostics[model]["leave_expiry_out_rmse_bp"] = float(
            np.sqrt(np.mean((fit - mid) ** 2)) * 10_000
        )
    diagnostics["merton"]["at_bound"] = merton_at_bound
    diagnostics["bates"]["at_bound"] = bates_at_bound
    garch, diagnostics["garch"] = fit_garch(spot_data)
    return (
        AdditionalModels(merton_params, bates, bates_jumps, garch, ml),
        predicted,
        diagnostics,
    )
