"""European option value and Greeks for analytical and stochastic models (OpenAI Codex)."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RegularGridInterpolator
from scipy.special import gammaln, ndtr, xlogy


@dataclass(frozen=True)
class Heston:
    """Store annualized risk-neutral parameters and the calibration snapshot variance."""

    kappa: float
    theta: float
    vol_of_vol: float
    rho: float
    initial_variance: float


@dataclass(frozen=True)
class Jumps:
    """Store risk-neutral lognormal jumps.

    Attributes:
        intensity: Expected number of jumps per year.
        log_mean: Mean of the log spot multiplier.
        log_std: Standard deviation of the log spot multiplier.
    """

    intensity: float
    log_mean: float
    log_std: float

    @property
    def mean_multiplier(self) -> float:
        """Return the expected spot multiplier conditional on one jump."""
        return float(np.exp(self.log_mean + 0.5 * self.log_std**2))


@dataclass(frozen=True)
class Merton:
    """Store the parameters of Merton's jump-diffusion model.

    Attributes:
        variance: Annual variance of the continuous diffusion.
        jumps: Independent risk-neutral Poisson jumps.
    """

    variance: float
    jumps: Jumps


def black_scholes(
    spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, variance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return undiscounted call value, delta, and gamma for positive time and variance."""
    # Black and Scholes (1973), https://doi.org/10.1086/260062
    log_width = np.sqrt(variance * tau)
    d1 = np.log(spot / strike) / log_width + 0.5 * log_width
    d2 = d1 - log_width
    delta = ndtr(d1)
    price = spot * delta - strike * ndtr(d2)
    gamma = np.exp(-0.5 * d1**2) / (np.sqrt(2 * np.pi) * spot * log_width)
    return price, delta, gamma


def leland(
    spot: np.ndarray,
    strike: np.ndarray,
    tau: np.ndarray,
    variance: np.ndarray,
    rebalance_years: np.ndarray,
    one_way_fee: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return writer-side call value, delta, and gamma with positive rehedging intervals."""
    # Leland (1985), https://doi.org/10.1111/j.1540-6261.1985.tb02383.x.
    # Leland's proportional cost is a round trip, while the auction charges per fill.
    variance_addition = (
        2 * one_way_fee * np.sqrt(2 / np.pi) * np.sqrt(variance / rebalance_years)
    )
    return black_scholes(spot, strike, tau, variance + variance_addition)


def merton(
    spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, params: Merton
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Price a Merton European call with a truncated Poisson mixture.

    Args:
        spot: Positive underlying prices.
        strike: Positive strikes, broadcastable with spot and maturity.
        tau: A nonempty array of positive maturities in years.
        params: Constant diffusion variance and risk-neutral jump parameters.

    Returns:
        Zero-carry call value, spot delta, and spot gamma.
    """
    # Merton (1976), https://doi.org/10.1016/0304-405X(76)90022-2.
    # Compensate the spot drift so the conditional forwards average back to spot.
    jumps = params.jumps
    rate = (jumps.intensity * tau)[..., None]
    tilted_rate = np.max(rate) * max(1, jumps.mean_multiplier)
    count = int(np.ceil(tilted_rate + 12 * np.sqrt(tilted_rate + 1) + 6))
    n = np.arange(count + 1)
    weights = np.exp(xlogy(n, rate) - rate - gammaln(n + 1))
    step = np.exp(
        n * (jumps.log_mean + 0.5 * jumps.log_std**2)
        - rate * (jumps.mean_multiplier - 1)
    )
    tau = tau[..., None]
    variance = params.variance + n * jumps.log_std**2 / tau
    value, delta, gamma = black_scholes(
        spot[..., None] * step, strike[..., None], tau, variance
    )
    return (
        np.sum(weights * value, axis=-1),
        np.sum(weights * step * delta, axis=-1),
        np.sum(weights * step**2 * gamma, axis=-1),
    )


def mean_variance(tau: np.ndarray, variance: np.ndarray, params: Heston) -> np.ndarray:
    """Return conditional expected average variance through maturity under Heston."""
    scaled_time = params.kappa * tau
    return params.theta + (variance - params.theta) * (
        -np.expm1(-scaled_time) / scaled_time
    )


class HestonFourier:
    """Evaluate zero-carry Heston or Bates call prices and Greeks by Fourier inversion."""

    def __init__(
        self, nodes: int = 160, cutoff: float = 400.0, jumps: Jumps | None = None
    ) -> None:
        """Create a reusable Fourier integration rule.

        Args:
            nodes: Number of Gauss–Legendre nodes.
            cutoff: Upper integration frequency.
            jumps: Optional independent lognormal jumps for Bates.
        """
        roots, weights = leggauss(nodes)
        self.u = 0.5 * cutoff * (roots + 1)
        self.weights = 0.5 * cutoff * weights / np.pi
        self.jumps = jumps

    def coefficients(
        self, tau: np.ndarray, params: Heston, share_measure: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the log characteristic function for a given pricing measure.

        Args:
            tau: Times to expiry in years.
            params: Risk-neutral stochastic variance parameters.
            share_measure: Whether to evaluate under the share numeraire.

        Returns:
            The variance-independent and variance-linear coefficients.
        """
        # Heston (1993), https://doi.org/10.1093/rfs/6.2.327.
        # Evaluate P1 under the share measure by shifting u to u−i. The
        # exp(−dτ) form avoids the branch jump of the reciprocal formulation.
        u = self.u - 1j if share_measure else self.u
        xi = params.vol_of_vol
        beta = params.kappa - 1j * params.rho * xi * u
        d = np.sqrt(beta**2 + xi**2 * (u**2 + 1j * u))
        g = (beta - d) / (beta + d)
        decay = np.exp(-d * tau[..., None])
        c = (params.kappa * params.theta / xi**2) * (
            (beta - d) * tau[..., None] - 2 * np.log((1 - g * decay) / (1 - g))
        )
        if self.jumps is not None:
            # Bates (1996), https://doi.org/10.1093/rfs/9.1.69.
            # The independent compound-Poisson factor adds to the log CF.
            j = self.jumps
            jump_exponent = np.expm1(1j * u * j.log_mean - 0.5 * (j.log_std * u) ** 2)
            c += (
                tau[..., None]
                * j.intensity
                * (jump_exponent - 1j * u * (j.mean_multiplier - 1))
            )
        v = (beta - d) * (1 - decay) / (xi**2 * (1 - g * decay))
        return c, v

    def evaluate(
        self,
        log_moneyness: np.ndarray,
        tau: np.ndarray,
        variance: np.ndarray,
        params: Heston,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return call value divided by spot, delta, and gamma multiplied by spot."""
        phase = np.exp(1j * log_moneyness[..., None] * self.u)
        c1, d1 = self.coefficients(tau, params, share_measure=True)
        c2, d2 = self.coefficients(tau, params, share_measure=False)
        weighted_1 = phase * np.exp(c1 + d1 * variance[..., None]) * self.weights
        weighted_2 = phase * np.exp(c2 + d2 * variance[..., None]) * self.weights
        delta = 0.5 + np.sum((weighted_1 / (1j * self.u)).real, axis=-1)
        prob_2 = 0.5 + np.sum((weighted_2 / (1j * self.u)).real, axis=-1)
        price = delta - np.exp(-log_moneyness) * prob_2
        log_gamma = np.sum(weighted_1.real, axis=-1)
        return price, delta, log_gamma


class HestonGreeks:
    """Interpolate Heston or Bates Greeks with exact evaluation outside the grid."""

    def __init__(
        self, min_tau: float, max_tau: float, params: Heston, jumps: Jumps | None = None
    ) -> None:
        """Build a trilinear lookup table over maturity, volatility, and moneyness.

        Args:
            min_tau: Smallest maturity on the grid, in years.
            max_tau: Largest maturity on the grid, in years.
            params: Risk-neutral stochastic variance parameters.
            jumps: Optional Bates jump parameters for the whole grid.
        """
        self.params = params
        self.fourier = HestonFourier(jumps=jumps)
        self.tau = np.linspace(min_tau, max_tau, 77)
        self.vol = np.linspace(0.05, 1.50, 81)
        self.log_m = np.linspace(-0.80, 0.80, 321)
        phase = np.exp(1j * self.fourier.u[:, None] * self.log_m)
        c, d = self.fourier.coefficients(self.tau, params, share_measure=True)
        phi = np.exp(c[:, None, :] + d[:, None, :] * self.vol[None, :, None] ** 2)
        phi *= self.fourier.weights
        delta = 0.5 + ((phi / (1j * self.fourier.u)) @ phase).real
        scaled_gamma = (phi @ phase).real
        self.lookup = RegularGridInterpolator(
            (self.tau, self.vol, self.log_m),
            np.stack((delta, scaled_gamma), axis=-1),
            bounds_error=False,
            fill_value=np.nan,
        )

    def evaluate(
        self, log_moneyness: np.ndarray, tau: np.ndarray, variance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return call delta and spot-scaled gamma and use quadrature beyond the grid."""
        log_moneyness, tau, variance = np.broadcast_arrays(log_moneyness, tau, variance)
        values = self.lookup((tau, np.sqrt(variance), log_moneyness))
        outside = np.isnan(values[..., 0])
        if outside.any():
            _, delta, gamma = self.fourier.evaluate(
                log_moneyness[outside], tau[outside], variance[outside], self.params
            )
            values[outside] = np.column_stack((delta, gamma))
        return values[..., 0], values[..., 1]
