"""Frozen experimental design and execution settings (OpenAI Codex)."""

from dataclasses import dataclass

HOURS_PER_YEAR = 365 * 24
DT = 1 / HOURS_PER_YEAR
FUNDAMENTALISTS = 50
MOMENTUM_TRADERS = 50
NOISE_TRADERS = 30
HEDGERS = 70
TRADERS = FUNDAMENTALISTS + MOMENTUM_TRADERS + NOISE_TRADERS + HEDGERS
INITIAL_ARMS = ("BS", "Mixed", "Heston", "Static", "Leland")
ADDITIONAL_ARMS = ("Merton", "Bates", "BS + GARCH", "BS + ML")
COMPOSITIONS = INITIAL_ARMS + ADDITIONAL_ARMS
MODEL_FAMILIES = (
    ("Classical analytical", ("BS", "Leland")),
    ("Advanced stochastic", ("Heston", "Merton", "Bates")),
    ("Data-driven", ("BS + GARCH", "BS + ML")),
)
HEDGING_MODELS = tuple(model for _, family in MODEL_FAMILIES for model in family)
ALL_MODEL_MIX = "Mixed seven"


@dataclass(frozen=True)
class Design:
    """Hold the pre-analysis constants for the clearing, option book and experiments."""

    steps: int = 2_000
    burn: int = 500
    window: int = 72
    validation_delay: int = 120
    blocks: int = 50
    seed: int = 20261212
    liquidity: tuple[float, ...] = (0.65, 0.80, 1.00, 1.25, 1.50)
    baseline: float = 1.00
    shock_log: float = -0.06
    shock_half_life: int = 6
    return_band: float = 0.04
    fee: float = 0.0002
    fundamental_gain: float = 0.60
    momentum_gain: float = 0.15
    trend_weight: float = 0.25
    noise_share: float = 0.35
    option_scale: float = 0.55
    capital_in_btc: float = 250.0
    strikes: tuple[float, ...] = (0.90, 0.95, 0.98, 1.0, 1.02, 1.05, 1.10)
    expiries_days: tuple[int, ...] = (100, 130)
    bs_ewma_half_life: int = 24
    variance_floor: float = 0.0025
    recovery_fraction: float = 0.99
    alpha: float = 0.05
    bootstrap_draws: int = 19_999
    skew_limit: float = 1.5
    outlier_limit: float = 6.0


DESIGN = Design()
