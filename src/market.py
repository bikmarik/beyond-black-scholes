"""Paired BTC batch auctions and self-financing ledgers (OpenAI Codex)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from scipy.stats import ncx2

from .calibration import Physical
from .config import (
    ADDITIONAL_ARMS,
    COMPOSITIONS,
    DESIGN,
    DT,
    FUNDAMENTALISTS,
    HEDGERS,
    HOURS_PER_YEAR,
    MOMENTUM_TRADERS,
    NOISE_TRADERS,
    TRADERS,
    Design,
)
from .forecasts import Garch, PriceCorrection, corrected_bs
from .options import HestonGreeks, Merton, black_scholes, leland, mean_variance, merton


@dataclass(frozen=True)
class MarketBook:
    """Hold contract and cohort mappings shared across all treatment arms."""

    strike: np.ndarray
    maturity: np.ndarray
    option_index: np.ndarray
    put: np.ndarray
    cadence: np.ndarray
    phase: np.ndarray
    liquidity: np.ndarray
    label: np.ndarray
    uses_heston: np.ndarray
    active: np.ndarray


@dataclass(frozen=True)
class Innovations:
    """Hold the seed-block drivers and the two sets of heterogeneous signal weights."""

    fundamental: np.ndarray
    variance: np.ndarray
    noise: np.ndarray
    fundamental_weights: np.ndarray
    momentum_weights: np.ndarray


@dataclass(frozen=True)
class RunBlock:
    """Return one independent seed block's metrics and optional diagnostic paths."""

    rows: list[dict[str, int | float | str]]
    paths: dict[str, np.ndarray]


@dataclass(frozen=True)
class ExtendedPricing:
    """Hold the pricing inputs shared by a seed-block partition.

    Attributes:
        merton: Calibrated continuous variance and jump law.
        bates: Precomputed Greeks for the calibrated Bates law.
        garch: Hourly conditional variance rule.
        ml: Fitted BS price correction.
    """

    merton: Merton
    bates: HestonGreeks
    garch: Garch
    ml: PriceCorrection


def build_book(
    physical: Physical,
    design: Design = DESIGN,
    compositions: tuple[str, ...] = COMPOSITIONS,
) -> MarketBook:
    """Build 35 matched option pairs and assign the book to every market.

    Args:
        physical: Fitted spot price used to scale relative strikes.
        design: Strikes, expiries, and liquidity design.
        compositions: Market arms to instantiate at each depth.

    Returns:
        Shared contracts and hedge schedules plus arm-level treatment assignments.
    """
    # Short calls and puts both contribute negative signed option gamma.
    strikes = np.asarray(design.strikes)
    expiries = np.asarray(design.expiries_days) / 365
    pairs_per_strike = HEDGERS // (2 * len(strikes))
    pair = np.tile(np.arange(pairs_per_strike), len(strikes))
    strike_index = np.repeat(np.arange(len(strikes)), pairs_per_strike)
    tenor = pair % len(expiries)
    contract = np.repeat(strike_index * len(expiries) + tenor, 2)
    put = np.repeat((pair + strike_index) % 2, 2)
    cadence = np.repeat(1 + (pair % 2), 2)
    phase = np.repeat(strike_index % (1 + pair % 2), 2)
    label = np.tile(compositions, len(design.liquidity))
    depth = np.repeat(design.liquidity, len(compositions))
    uses_heston = (label[:, None] == "Heston") | (
        (label[:, None] == "Mixed") & (np.arange(HEDGERS) % 2 == 1)
    )
    return MarketBook(
        strike=np.repeat(strikes, len(expiries)) * physical.spot,
        maturity=np.tile(expiries, len(strikes)),
        option_index=contract,
        put=put,
        cadence=cadence,
        phase=phase,
        liquidity=depth,
        label=label,
        uses_heston=uses_heston,
        active=label != "Static",
    )


def innovations(
    seed: np.random.SeedSequence, physical: Physical, design: Design
) -> Innovations:
    """Draw common exogenous drivers with exact CIR marginals and a Gaussian copula."""
    # Gao et al. (2023), https://arxiv.org/abs/2310.18755, motivates separate
    # fundamental, momentum and volatility drivers in an endogenous price model.
    rng = np.random.default_rng(seed)
    normal_f, normal_v = rng.normal(size=(2, design.steps))
    sigma = physical.vol_of_vol
    kappa = physical.kappa
    decay = np.exp(-kappa * DT)
    cir_scale = sigma**2 * (1 - decay) / (4 * kappa)
    degrees = 4 * kappa * physical.theta / sigma**2
    correlated = physical.rho * normal_f + np.sqrt(1 - physical.rho**2) * normal_v
    probabilities = np.clip(ndtr(correlated), 1e-12, 1 - 1e-12)
    values = np.empty(design.steps + 1)
    values[0] = physical.theta
    for step, quantile in enumerate(probabilities):
        values[step + 1] = cir_scale * ncx2.ppf(
            quantile, degrees, decay * values[step] / cir_scale
        )
    increments = np.sqrt(values[:-1] * DT) * normal_f
    fundamental = np.r_[0.0, np.cumsum(increments)]
    ages = np.arange(design.steps - design.burn)
    fundamental[design.burn + 1 :] += design.shock_log * np.exp2(
        -ages / design.shock_half_life
    )
    noise = rng.normal(size=(design.steps, NOISE_TRADERS))
    fund_weights = rng.uniform(0.75, 1.25, size=FUNDAMENTALISTS)
    mom_weights = rng.uniform(0.75, 1.25, size=MOMENTUM_TRADERS)
    return Innovations(
        fundamental,
        values,
        noise,
        fund_weights / fund_weights.sum(),
        mom_weights / mom_weights.sum(),
    )


def clear_auction(
    orders: np.ndarray, depth: np.ndarray, band: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill opposing orders and ration the majority side beyond provider capacity."""
    # Buis et al. (2024), https://doi.org/10.1016/j.jedc.2024.104880, and
    # Frey and Stremme (1997), https://doi.org/10.1111/1467-9965.00036,
    # motivate finite elasticity. The capped batch auction here is a separate mechanism.
    buys = np.maximum(orders, 0).sum(axis=1)
    sells = np.maximum(-orders, 0).sum(axis=1)
    limit = depth * band
    buy_scale = np.divide(
        np.minimum(buys, sells + limit), buys, out=np.ones_like(buys), where=buys != 0
    )
    sell_scale = np.divide(
        np.minimum(sells, buys + limit),
        sells,
        out=np.ones_like(sells),
        where=sells != 0,
    )
    filled = orders * np.where(orders > 0, buy_scale[:, None], sell_scale[:, None])
    imbalance = np.clip(buys - sells, -limit, limit)
    return filled, imbalance / depth, -imbalance


def synchronisation(orders: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean pairwise signed-order correlation and the constant-series count."""
    centered = orders - orders.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    nonconstant = norm > 1e-12
    unit = np.divide(centered, norm, out=np.zeros_like(centered), where=nonconstant)
    num_agents = orders.shape[2]
    off_diagonal_sum = np.square(unit.sum(axis=2)).sum(axis=0) - nonconstant.sum(axis=1)
    return off_diagonal_sum / (num_agents * (num_agents - 1)), (~nonconstant).sum(
        axis=1
    )


def simulate(
    block: int,
    seed: np.random.SeedSequence,
    physical: Physical,
    greeks: HestonGreeks,
    book: MarketBook,
    design: Design = DESIGN,
    retain: bool = False,
    pricing: ExtendedPricing | None = None,
) -> RunBlock:
    """Simulate one independent block of paired market arms.

    Args:
        block: Seed-block identifier written to outcomes.
        seed: Independent source of drivers shared across the block.
        physical: Calibrated spot and fundamental variance parameters.
        greeks: Pricing grid for Heston hedgers.
        book: Contracts, schedules, and pricing-model assignments.
        design: Auction, shock, and measurement settings.
        retain: Whether to keep individual ledgers and aggregate paths.
        pricing: Fitted inputs for the Merton, Bates, GARCH, and ML arms.

    Returns:
        One outcome per arm and depth, plus any retained paths.

    Raises:
        ValueError: If an extended arm is requested without its pricing inputs.
    """
    drivers = innovations(seed, physical, design)
    markets = len(book.label)
    n_nonhedgers = TRADERS - HEDGERS
    hedger_slice = slice(n_nonhedgers, TRADERS)
    depth = book.liquidity * physical.depth_scale
    contracts = design.option_scale * physical.depth_scale / HEDGERS
    q_params = greeks.params
    variance_ratio = q_params.initial_variance / physical.theta
    ewma_weight = 1 - np.exp2(-1 / design.bs_ewma_half_life)
    put = book.put
    idx = book.option_index
    uses_leland = book.label == "Leland"
    rebalance_years = book.cadence * DT
    merton_markets, bates_markets, garch_markets, ml_markets = (
        book.label == label for label in ADDITIONAL_ARMS
    )
    extended = np.isin(book.label, ADDITIONAL_ARMS).any()
    if extended and pricing is None:
        raise ValueError(
            "The additional market arms require fitted pricing parameters."
        )
    if pricing is not None:
        garch_state = np.full(
            np.count_nonzero(garch_markets), pricing.garch.unconditional
        )
        bates_variance_ratio = pricing.bates.params.initial_variance / physical.theta

    log_spot = np.zeros(markets)
    trend = np.zeros(markets)
    realized = np.full(markets, physical.theta)
    spot = np.full(markets, physical.spot)
    tau = book.maturity
    bs_var = mean_variance(
        tau, np.full((markets, 1), q_params.initial_variance), q_params
    )
    opening_call, opening_delta, _ = black_scholes(
        spot[:, None], book.strike, tau, bs_var
    )
    initial_mark = (
        opening_call[:, idx] + put * (book.strike[idx] - spot[:, None])
    ) * contracts
    holdings = np.zeros((markets, TRADERS))
    holdings[:, hedger_slice] = contracts * (opening_delta[:, idx] - put)
    capital = design.capital_in_btc * physical.spot
    cash = capital - holdings * spot[:, None]
    cash[:, hedger_slice] += initial_mark
    provider_cash = -cash.sum(axis=1)
    provider_btc = -holdings.sum(axis=1)
    orders = np.zeros_like(holdings)
    prices = np.empty((design.steps + 1, markets))
    prices[0] = spot
    gamma_at_shock = np.zeros(markets)
    gross_post_qty = np.zeros(markets)
    unfilled_post_qty = np.zeros(markets)
    hedge_flow = np.zeros(markets)
    post_orders = np.empty((design.window, markets, HEDGERS))
    error_ss = np.zeros((markets, HEDGERS))
    static_error_ss = np.zeros_like(error_ss)
    prev_mark = initial_mark
    prev_pnl = np.zeros_like(initial_mark)
    static_holdings = holdings[:, hedger_slice].copy()
    anchor = (
        {
            name: np.empty((design.steps, markets), dtype=np.float64)
            for name in (
                "variance_input",
                "signed_gamma_btc_per_usd",
                "provider_btc",
                "provider_cash",
                "hedge_fill_btc",
                "trade_volume_btc",
                "unfilled_btc",
                "realized_variance",
            )
        }
        if retain
        else {}
    )
    # Preserve sub-dollar cash changes against eight-digit starting balances.
    tape = (
        {
            field: np.empty(
                (design.steps, markets, TRADERS),
                dtype=np.float64 if field == "cash_usd" else np.float32,
            )
            for field in (
                "orders_btc",
                "fills_btc",
                "holdings_btc",
                "cash_usd",
                "pnl_usd",
            )
        }
        if retain
        else {}
    )
    start_mom = FUNDAMENTALISTS
    start_noise = start_mom + MOMENTUM_TRADERS
    total_noise = design.noise_share * physical.depth_scale * physical.hourly_rms
    fund_gain = design.fundamental_gain * physical.depth_scale
    mom_gain = design.momentum_gain * physical.depth_scale
    for step in range(design.steps):
        orders[:, :start_mom] = (
            fund_gain
            * (drivers.fundamental[step + 1] - log_spot)[:, None]
            * drivers.fundamental_weights
        )
        orders[:, start_mom:start_noise] = (
            mom_gain * trend[:, None] * drivers.momentum_weights
        )
        orders[:, start_noise:n_nonhedgers] = (
            total_noise * drivers.noise[step] / np.sqrt(NOISE_TRADERS)
        )
        tau = book.maturity - step * DT
        variance = variance_ratio * np.maximum(realized, design.variance_floor)
        bs_var = mean_variance(tau, variance[:, None], q_params)
        _, bs_delta, bs_gamma = black_scholes(spot[:, None], book.strike, tau, bs_var)
        h_delta, h_log_gamma = greeks.evaluate(
            np.log(spot[:, None] / book.strike), tau, variance[:, None]
        )
        delta = np.where(book.uses_heston, h_delta[:, idx], bs_delta[:, idx])
        gamma = np.where(
            book.uses_heston, h_log_gamma[:, idx] / spot[:, None], bs_gamma[:, idx]
        )
        _, leland_delta, leland_gamma = leland(
            spot[uses_leland, None],
            book.strike[idx],
            tau[idx],
            bs_var[uses_leland][:, idx],
            rebalance_years,
            design.fee,
        )
        delta[uses_leland] = leland_delta
        gamma[uses_leland] = leland_gamma
        if pricing is not None:
            snapshot_anchor = mean_variance(
                tau, np.asarray(q_params.initial_variance), q_params
            )
            if merton_markets.any():
                _, merton_delta, merton_gamma = merton(
                    spot[merton_markets, None], book.strike, tau, pricing.merton
                )
                delta[merton_markets] = merton_delta[:, idx]
                gamma[merton_markets] = merton_gamma[:, idx]
            bates_spot = spot[bates_markets, None]
            bates_variance = bates_variance_ratio * np.maximum(
                realized[bates_markets, None], design.variance_floor
            )
            bates_delta, bates_scaled_gamma = pricing.bates.evaluate(
                np.log(bates_spot / book.strike), tau, bates_variance
            )
            delta[bates_markets] = bates_delta[:, idx]
            gamma[bates_markets] = bates_scaled_gamma[:, idx] / bates_spot
            forecast = pricing.garch.forecast_average(garch_state[:, None], tau)
            garch_var = snapshot_anchor * forecast / pricing.garch.unconditional
            _, garch_delta, garch_gamma = black_scholes(
                spot[garch_markets, None], book.strike, tau, garch_var
            )
            delta[garch_markets] = garch_delta[:, idx]
            gamma[garch_markets] = garch_gamma[:, idx]
            ml_var = pricing.ml.variance * bs_var[ml_markets] / snapshot_anchor
            _, corrected_delta, corrected_gamma = corrected_bs(
                spot[ml_markets, None], book.strike, tau, ml_var, pricing.ml
            )
            delta[ml_markets] = corrected_delta[:, idx]
            gamma[ml_markets] = corrected_gamma[:, idx]
        delta -= put
        signed_gamma = -contracts * gamma.sum(axis=1)
        if step == design.burn:
            gamma_at_shock[:] = signed_gamma
        scheduled = step % book.cadence == book.phase
        orders[:, hedger_slice] = np.where(
            scheduled & book.active[:, None],
            contracts * delta - holdings[:, hedger_slice],
            0,
        )

        fills, log_return, provider_fill = clear_auction(
            orders, depth, design.return_band
        )
        prev_spot = spot
        log_spot += log_return
        spot = physical.spot * np.exp(log_spot)
        prices[step + 1] = spot
        fees = design.fee * np.abs(fills)
        holdings += fills
        cash -= (fills + fees) * spot[:, None]
        provider_btc += provider_fill
        provider_cash += (fees.sum(axis=1) - provider_fill) * spot
        realized += ewma_weight * (log_return**2 * HOURS_PER_YEAR - realized)
        if pricing is not None:
            garch_state = pricing.garch.update(garch_state, log_return[garch_markets])
        trend += design.trend_weight * (log_return - trend)

        next_tau = tau - DT
        mark_var = mean_variance(
            next_tau,
            variance_ratio * np.maximum(realized[:, None], design.variance_floor),
            q_params,
        )
        mark_call, _, _ = black_scholes(spot[:, None], book.strike, next_tau, mark_var)
        mark = contracts * (
            mark_call[:, idx] + put * (book.strike[idx] - spot[:, None])
        )
        pnl = (
            cash[:, hedger_slice]
            + spot[:, None] * holdings[:, hedger_slice]
            - mark
            - capital
        )
        offset = step - design.burn
        if 0 <= offset < design.window:
            post_orders[offset] = orders[:, hedger_slice]
            gross_post_qty += np.abs(orders).sum(axis=1)
            unfilled_post_qty += np.abs(orders - fills).sum(axis=1)
            hedge_flow += fills[:, hedger_slice].sum(axis=1)
            error_ss += ((pnl - prev_pnl) / (contracts * physical.spot)) ** 2
            static_change = static_holdings * (spot - prev_spot)[:, None] - (
                mark - prev_mark
            )
            static_error_ss += (static_change / (contracts * physical.spot)) ** 2
        prev_mark = mark
        prev_pnl = pnl
        if retain:
            tape["orders_btc"][step] = orders
            tape["fills_btc"][step] = fills
            tape["holdings_btc"][step] = holdings
            tape["cash_usd"][step] = cash
            tape["pnl_usd"][step, :, :n_nonhedgers] = (
                cash[:, :n_nonhedgers]
                + spot[:, None] * holdings[:, :n_nonhedgers]
                - capital
            )
            tape["pnl_usd"][step, :, hedger_slice] = pnl
            anchor["variance_input"][step] = variance
            anchor["signed_gamma_btc_per_usd"][step] = signed_gamma
            anchor["provider_btc"][step] = provider_btc
            anchor["provider_cash"][step] = provider_cash
            anchor["hedge_fill_btc"][step] = fills[:, hedger_slice].sum(axis=1)
            anchor["trade_volume_btc"][step] = (
                np.abs(fills).sum(axis=1) + abs(provider_fill)
            ) / 2
            anchor["unfilled_btc"][step] = np.abs(orders - fills).sum(axis=1)
            anchor["realized_variance"][step] = realized

    sync, constant = synchronisation(post_orders)
    pre_shock = prices[design.burn]
    shock_path = prices[design.burn + 1 : design.burn + design.window + 1] / pre_shock
    trough = shock_path.argmin(axis=0)
    drawdown = np.maximum(0, 1 - shock_path.min(axis=0))
    good = shock_path >= design.recovery_fraction
    after = np.arange(design.window)[:, None] > trough
    recovered = (good & after).any(axis=0)
    recovery = (good & after).argmax(axis=0) - trough
    settled = np.diff(np.log(prices[design.burn + design.validation_delay :]), axis=0)
    facts = return_facts(settled)
    rows = []
    for index, label in enumerate(book.label):
        rows.append(
            {
                "block": block,
                "composition": str(label),
                "liquidity": float(book.liquidity[index]),
                "drawdown": float(drawdown[index]),
                "synchronisation": float(sync[index]),
                "constant_order_series": int(constant[index]),
                "recovered": int(recovered[index]),
                "recovery_hours": int(recovery[index])
                if recovered[index]
                else float("nan"),
                "gamma_at_shock_btc_per_usd": float(gamma_at_shock[index]),
                "hedge_flow_btc": float(hedge_flow[index]),
                "unfilled_share": float(
                    unfilled_post_qty[index] / gross_post_qty[index]
                ),
                "hedge_rmse_bp": float(
                    10_000 * np.sqrt(error_ss[index].mean() / design.window)
                ),
                "static_rmse_bp": float(
                    10_000 * np.sqrt(static_error_ss[index].mean() / design.window)
                ),
                **{name: float(values[index]) for name, values in facts.items()},
            }
        )
    paths = (
        {
            **anchor,
            **tape,
            "spot_usd": prices,
            "fundamental_usd": physical.spot * np.exp(drivers.fundamental),
            "physical_variance": drivers.variance,
            "composition": book.label,
            "liquidity": book.liquidity,
            "uses_heston": book.uses_heston,
            "uses_leland": uses_leland,
            "hedge_strike": book.strike[idx],
            "hedge_maturity_years": book.maturity[idx],
            "hedge_is_put": book.put,
            "hedge_contracts_btc": np.repeat(-contracts, HEDGERS),
        }
        if retain
        else {}
    )
    if retain:
        hedge_model = np.broadcast_to(
            np.where(book.label == "Mixed", "BS", book.label)[:, None],
            book.uses_heston.shape,
        ).copy()
        hedge_model[book.uses_heston] = "Heston"
        paths["hedge_model"] = hedge_model
    return RunBlock(rows, paths)


def return_facts(returns: np.ndarray) -> dict[str, np.ndarray]:
    """Measure hourly scale, excess kurtosis and absolute-return autocorrelation."""
    centered = returns - returns.mean(axis=0)
    variance = np.mean(centered**2, axis=0)
    result = {
        "annualized_volatility": np.sqrt(variance * HOURS_PER_YEAR),
        "excess_kurtosis": np.mean(centered**4, axis=0) / variance**2 - 3,
    }
    abs_centered = np.abs(returns) - np.abs(returns).mean(axis=0)
    denominator = np.square(abs_centered).sum(axis=0)
    for lag in (1, 6, 24):
        result[f"abs_acf_{lag}h"] = (abs_centered[lag:] * abs_centered[:-lag]).sum(
            axis=0
        ) / denominator
    return result
