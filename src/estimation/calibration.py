"""Fit physical variance and risk-neutral pricing separately (OpenAI Codex)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..acquire import CUTOFF_US
from ..models.options import Heston, HestonFourier
from ..simulation.config import HOURS_PER_YEAR

SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
QUOTE_DAY = pd.Timestamp("2023-12-01", tz="UTC")
HOUR_MS = 3_600_000
ParameterBounds = tuple[tuple[float, ...], tuple[float, ...]]
HESTON_BOUNDS: ParameterBounds = (
    (0.3, 0.04, 0.10, -0.95, 0.04),
    (25.0, 1.50, 5.00, 0.95, 1.50),
)


@dataclass(frozen=True)
class Physical:
    """Hold empirical spot scale and annualized physical variance dynamics."""

    spot: float
    depth_scale: float
    hourly_rms: float
    theta: float
    kappa: float
    vol_of_vol: float
    rho: float
    train_hours: int
    holdout_hours: int
    daily_observations: int
    daily_persistence: float


@dataclass(frozen=True)
class OptionFit:
    """Hold risk-neutral parameters and residual diagnostics for the snapshot fit."""

    params: Heston
    snapshot_spot: float
    quotes: int
    maturities: int
    midpoint_rmse_bp: float
    midpoint_inside_spread: float
    at_bound: bool


def read_spot(path: Path) -> pd.DataFrame:
    """Load sorted, positive hourly candles and reject duplicates, gaps, or invalid values."""
    source = pd.read_csv(path, dtype={"open_time_ms": "int64"})
    numeric = source[["open", "close", "volume_btc"]].to_numpy(dtype=float)
    if len(source) < 2 or not (np.isfinite(numeric).all() and (numeric > 0).all()):
        raise ValueError("Candles need finite positive open, close and volume.")
    time_ms = source["open_time_ms"].to_numpy()
    if time_ms[0] % HOUR_MS or not (np.diff(time_ms) == HOUR_MS).all():
        raise ValueError("Candle interval starts must be contiguous UTC hours.")
    return source.set_index(
        pd.to_datetime(source.pop("open_time_ms"), unit="ms", utc=True)
    )


def fit_physical(spot: pd.DataFrame) -> Physical:
    """Fit variance moments to complete pre-split UTC days and use median BTC hourly volume."""
    train = spot.loc[spot.index < SPLIT]
    holdout = spot.loc[spot.index >= SPLIT]
    if min(len(train), len(holdout)) < 60 * 24:
        raise ValueError(
            "Calibration and validation each need at least 60 observed days."
        )
    intraday = np.log(train["close"] / train["open"])
    groups = intraday.groupby(intraday.index.normalize())
    complete_days = groups.size() == 24
    daily_v = (intraday**2).resample("1D").sum()[complete_days].to_numpy() * 365
    daily_ret = groups.sum()[complete_days].to_numpy()
    theta = float(np.mean(daily_v))
    prev = daily_v[:-1] - theta
    nxt = daily_v[1:] - theta
    # Match the stationary CIR mean and variance plus its daily conditional slope.
    slope = float(np.clip(np.dot(prev, nxt) / np.dot(prev, prev), 0.05, 0.995))
    kappa = float(-365 * np.log(slope))
    vol_of_vol = float(np.sqrt(2 * kappa * np.var(daily_v, ddof=1) / theta))
    rho = float(
        np.clip(np.corrcoef(daily_ret[1:], nxt - slope * prev)[0, 1], -0.75, 0.75)
    )
    if not np.isfinite((theta, kappa, vol_of_vol, rho)).all():
        raise ValueError("Spot returns do not identify finite variance moments.")
    return Physical(
        spot=float(train["close"].iloc[-1]),
        depth_scale=float(train["volume_btc"].median()),
        hourly_rms=float(np.sqrt(theta / HOURS_PER_YEAR)),
        theta=theta,
        kappa=kappa,
        vol_of_vol=vol_of_vol,
        rho=rho,
        train_hours=len(train),
        holdout_hours=len(holdout),
        daily_observations=len(daily_v),
        daily_persistence=slope,
    )


def fit_options(
    path: Path, spot: pd.DataFrame, bounds: ParameterBounds = HESTON_BOUNDS
) -> tuple[OptionFit, pd.DataFrame]:
    """Fit Heston to filtered out-of-the-money quote midpoints.

    Args:
        path: Raw Deribit snapshot.
        spot: Validated spot candle frame used to convert coin-denominated premiums.
        bounds: Lower and upper bounds in Heston parameter order.

    Returns:
        Model calibration and per-quote price diagnostics.
    """
    # Matic et al. (2023), https://doi.org/10.1007/s11147-023-09194-6,
    # motivates a separate options-price fit. This implementation fits Heston directly.
    frame = pd.read_csv(path)
    reference = float(spot.loc[QUOTE_DAY, "open"])
    numeric = frame[
        [
            "timestamp",
            "local_timestamp",
            "strike_price",
            "expiration",
            "bid_price",
            "ask_price",
            "underlying_price",
        ]
    ]
    frame = frame.loc[np.isfinite(numeric).all(axis=1)].copy()
    frame = frame.loc[
        (frame["timestamp"] <= frame["local_timestamp"])
        & (frame["local_timestamp"] <= CUTOFF_US)
        & (frame["timestamp"] >= CUTOFF_US - 60_000_000)
        & (frame["strike_price"] > 0)
        & (frame["underlying_price"] > 0)
        & (frame["ask_price"] >= frame["bid_price"])
        & (frame["bid_price"] > 0)
    ].copy()
    if not frame["symbol"].is_unique:
        raise ValueError("The quote snapshot must contain unique option instruments.")
    days = (frame["expiration"] - CUTOFF_US) / 86_400_000_000
    log_m = np.log(frame["underlying_price"] / frame["strike_price"])
    midpoint = (frame["bid_price"] + frame["ask_price"]) / 2
    relative_spread = (frame["ask_price"] - frame["bid_price"]) / midpoint
    is_put = frame["type"] == "put"
    keep = (
        days.between(14, 240)
        & (log_m.abs() <= 0.25)
        & (relative_spread <= 0.35)
        & ((is_put & (log_m >= 0)) | ((frame["type"] == "call") & (log_m <= 0)))
    )
    frame = frame.loc[keep].copy()
    if len(frame) < 25 or frame["expiration"].nunique() < 3:
        raise ValueError(
            "Heston calibration requires at least 25 quotes across three expiries."
        )
    tau = days.loc[keep].to_numpy() / 365
    m = log_m.loc[keep].to_numpy()
    put = is_put.loc[keep].to_numpy()
    conversion = reference / frame["underlying_price"].to_numpy()
    bid = frame["bid_price"].to_numpy() * conversion
    ask = frame["ask_price"].to_numpy() * conversion
    mid = 0.5 * (bid + ask)
    parity = np.where(put, np.exp(-m) - 1, 0)
    # Equal weight in maturity/strike units after scaling by √τ as a vega proxy.
    weights = 10_000 / np.sqrt(tau)
    fourier = HestonFourier()
    lower, upper = bounds
    starts = (
        [3.0, 0.35, 0.8, -0.4, 0.25],
        [8.0, 0.5, 1.5, 0.1, 0.35],
        [1.0, 0.25, 2.0, -0.7, 0.35],
    )

    def residual(values: np.ndarray) -> np.ndarray:
        """Return vega-proxy-scaled differences between model values and quote midpoints."""
        params = Heston(*values)
        call, _, _ = fourier.evaluate(
            m, tau, np.full_like(m, params.initial_variance), params
        )
        return weights * (call + parity - mid)

    fits = [
        least_squares(residual, start, bounds=(lower, upper), max_nfev=300)
        for start in starts
    ]
    successes = [fit for fit in fits if fit.success]
    if not successes:
        raise RuntimeError("All risk-neutral Heston calibrations failed to converge.")
    best = min(successes, key=lambda fit: fit.cost)
    fitted = mid + best.fun / weights
    diagnostics = frame.assign(
        years=tau,
        log_forward_moneyness=m,
        bid_normalized=bid,
        mid_normalized=mid,
        ask_normalized=ask,
        model_normalized=fitted,
    )
    return OptionFit(
        params=Heston(*map(float, best.x)),
        snapshot_spot=reference,
        quotes=len(frame),
        maturities=frame["expiration"].nunique(),
        midpoint_rmse_bp=float(np.sqrt(np.mean((fitted - mid) ** 2)) * 10_000),
        midpoint_inside_spread=float(np.mean((fitted >= bid) & (fitted <= ask))),
        at_bound=bool(np.any(best.active_mask)),
    ), diagnostics
