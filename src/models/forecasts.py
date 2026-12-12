"""Price corrections and volatility forecasting models (OpenAI Codex)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from ..simulation.config import HOURS_PER_YEAR
from .options import black_scholes

# Fixed experts are two-state lognormal mixtures with both volatility and
# skew variation. Expert 0 is the uncorrected BS model.
_COMPONENT_VOL = np.array(
    [
        [1.00, 1.00],
        [0.72, 0.72],
        [0.87, 0.87],
        [1.15, 1.15],
        [1.35, 1.35],
        [1.20, 0.76],
        [0.76, 1.20],
        [1.42, 0.70],
        [0.70, 1.42],
    ]
)
_COMPONENT_SHIFT = np.array(
    [
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [-0.32, 0.16],
        [-0.16, 0.32],
        [-0.60, 0.30],
        [-0.30, 0.60],
    ]
)
_COMPONENT_PROBABILITY = np.array(
    [
        [0.25, 0.75],
        [0.25, 0.75],
        [0.25, 0.75],
        [0.25, 0.75],
        [0.25, 0.75],
        [0.25, 0.75],
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.25],
    ]
)
_COMPONENT_VOL.setflags(write=False)
_COMPONENT_SHIFT.setflags(write=False)
_COMPONENT_PROBABILITY.setflags(write=False)


@dataclass(frozen=True)
class Garch:
    """Hold hourly GARCH(1,1) coefficients in log-return units.

    Attributes:
        omega: Variance intercept.
        alpha: Weight on the last squared return.
        beta: Weight on the last variance forecast.
    """

    omega: float
    alpha: float
    beta: float

    @property
    def unconditional(self) -> float:
        """Return unconditional hourly variance when alpha plus beta is below one."""
        return self.omega / (1 - self.alpha - self.beta)

    def update(self, variance: ArrayLike, last_return: ArrayLike) -> np.ndarray:
        """Forecast the next hourly variance after the latest return is observable.

        Args:
            variance: Previous conditional variance.
            last_return: Most recently observed log return.

        Returns:
            Updated hourly variance, broadcast over the supplied inputs.
        """
        # Bollerslev (1986), https://doi.org/10.1016/0304-4076(86)90063-1.
        last_return = np.asarray(last_return)
        return np.asarray(
            self.omega + self.alpha * last_return**2 + self.beta * np.asarray(variance)
        )

    def forecast_path(self, returns: np.ndarray, initial: float) -> np.ndarray:
        """Filter returns into causal one-hour variance forecasts.

        Args:
            returns: Nonempty sequence of observed hourly log returns.
            initial: Variance used for the first forecast.

        Returns:
            Variance forecasts aligned with the returns they predict.
        """
        inputs = self.omega + self.alpha * np.r_[0.0, returns[:-1] ** 2]
        return lfilter([1.0], [1.0, -self.beta], inputs, zi=[initial - self.omega])[0]

    def forecast_average(self, variance: ArrayLike, years: ArrayLike) -> np.ndarray:
        """Average expected one-hour variances over a maturity horizon.

        Args:
            variance: Forecast for the first hour.
            years: Positive time to maturity in years.

        Returns:
            Mean hourly variance over the horizon.
        """
        count = np.maximum(1, np.asarray(years) * HOURS_PER_YEAR)
        persistence = self.alpha + self.beta
        weight = (1 - persistence**count) / (count * (1 - persistence))
        return np.asarray(
            self.unconditional + (np.asarray(variance) - self.unconditional) * weight
        )


@dataclass(frozen=True)
class PriceCorrection:
    """Hold the coefficients of the learned BS price correction.

    Attributes:
        variance: Annual flat BS variance fitted before learning the correction.
        weights: One simplex coefficient per fixed pricing expert.
    """

    variance: float
    weights: tuple[float, ...]


def correction_experts(
    spot: np.ndarray,
    strike: np.ndarray,
    tau: np.ndarray,
    variance: np.ndarray,
    selected: np.ndarray | slice = slice(None),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate every selected expert for each option contract.

    Args:
        spot: Positive underlying price.
        strike: Positive option strike.
        tau: Positive maturity in years.
        variance: Positive annual variance delivered by the BS baseline.
        selected: Expert mask or slice, in the order of the fixed dictionary.

    Returns:
        Call prices, spot deltas, and spot gammas with experts on the final axis.
    """
    weights = _COMPONENT_PROBABILITY[selected]
    shifts = np.exp(np.sqrt(tau[..., None, None]) * _COMPONENT_SHIFT[selected])
    # Each expert has expected forward equal to the current zero-carry spot.
    mult = shifts / np.sum(weights * shifts, axis=-1, keepdims=True)
    value, delta, gamma = black_scholes(
        spot[..., None, None] * mult,
        strike[..., None, None],
        tau[..., None, None],
        variance[..., None, None] * _COMPONENT_VOL[selected] ** 2,
    )
    return (
        np.sum(weights * value, axis=-1),
        np.sum(weights * mult * delta, axis=-1),
        np.sum(weights * mult**2 * gamma, axis=-1),
    )


def corrected_bs(
    spot: np.ndarray,
    strike: np.ndarray,
    tau: np.ndarray,
    variance: np.ndarray,
    params: PriceCorrection,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the learned correction to the BS price and spot sensitivities.

    Args:
        spot: Positive underlying price.
        strike: Positive option strike.
        tau: Positive maturity in years.
        variance: Positive current annual variance before correction.
        params: Fitted expert weights on the simplex.

    Returns:
        Corrected call value, spot delta, and spot gamma.
    """
    # Almeida et al. (2023), https://doi.org/10.1080/07350015.2022.2099871,
    # motivates learning a correction after fitting a pricing baseline.
    weights = np.asarray(params.weights)
    positive = weights > 0
    values = correction_experts(spot, strike, tau, variance, positive)
    value, delta, gamma = values
    return (
        value @ weights[positive],
        delta @ weights[positive],
        gamma @ weights[positive],
    )
