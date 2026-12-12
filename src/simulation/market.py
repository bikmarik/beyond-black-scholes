"""Paired BTC batch auctions and self-financing ledgers (OpenAI Codex)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from scipy.stats import ncx2

from ..estimation.calibration import Physical
from ..models.forecasts import Garch, PriceCorrection, corrected_bs
from ..models.options import (
    HestonGreeks,
    Merton,
    black_scholes,
    leland,
    mean_variance,
    merton,
)
from .config import (
    ADDITIONAL_ARMS,
    ALL_MODEL_MIX,
    COMPOSITIONS,
    DESIGN,
    DT,
    FUNDAMENTALISTS,
    HEDGERS,
    HEDGING_MODELS,
    HOURS_PER_YEAR,
    MOMENTUM_TRADERS,
    NOISE_TRADERS,
    TRADERS,
    Design,
)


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
    hedge_model: np.ndarray
    model_masks: dict[str, np.ndarray]
    active: np.ndarray

    @property
    def uses_heston(self) -> np.ndarray:
        """Return the individual Heston assignment mask."""
        return self.model_masks["Heston"]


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
    mix_rotation: int = 0,
    mixed_sets: dict[str, tuple[str, ...]] | None = None,
) -> MarketBook:
    """Build 35 matched option pairs and assign the book to every market.

    Args:
        physical: Fitted spot price used to scale relative strikes.
        design: Strikes, expiries, and liquidity design.
        compositions: Market arms to instantiate at each depth.
        mix_rotation: Rotation of model labels on the exploratory mixed book.
        mixed_sets: Optional labels mapped to the pricing models in each additional mix.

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
    label = np.tile(np.asarray(compositions, dtype="U16"), len(design.liquidity))
    depth = np.repeat(design.liquidity, len(compositions))
    hedge_model = np.broadcast_to(label[:, None], (len(label), HEDGERS)).copy()
    hedge_model[label == "Mixed"] = np.where(
        np.arange(HEDGERS) % 2 == 1, "Heston", "BS"
    )
    if ALL_MODEL_MIX in compositions:
        if len(strikes) != len(HEDGING_MODELS):
            raise ValueError(
                "The seven-model mix requires one strike cohort per model."
            )
        # Each ordinal within a strike cohort visits every model once across
        # strikes. Expiry and rehedging cadence therefore balance by model.
        slots = np.arange(HEDGERS) % (2 * pairs_per_strike)
        across_strikes = np.repeat(strike_index, 2)
        indices = (slots + across_strikes + mix_rotation) % len(HEDGING_MODELS)
        hedge_model[label == ALL_MODEL_MIX] = np.asarray(HEDGING_MODELS)[indices]
    if mixed_sets is not None:
        for name, models in mixed_sets.items():
            if len(set(models)) != len(models) or not set(models).issubset(
                HEDGING_MODELS
            ):
                raise ValueError(f"{name} must assign distinct supported hedge models.")
            if not 2 <= len(models) <= HEDGERS:
                raise ValueError(f"{name} must contain at least two models.")
            assignment = (np.arange(HEDGERS) + mix_rotation) % len(models)
            hedge_model[label == name] = np.asarray(models)[assignment]
    return MarketBook(
        strike=np.repeat(strikes, len(expiries)) * physical.spot,
        maturity=np.tile(expiries, len(strikes)),
        option_index=contract,
        put=put,
        cadence=cadence,
        phase=phase,
        liquidity=depth,
        label=label,
        hedge_model=hedge_model,
        model_masks={model: hedge_model == model for model in HEDGING_MODELS},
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


def hedge_greeks(
    book: MarketBook,
    greeks: HestonGreeks,
    pricing: ExtendedPricing | None,
    spot: np.ndarray,
    annual_ewma: np.ndarray,
    garch_state: np.ndarray | None,
    tau: np.ndarray,
    physical: Physical,
    design: Design,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every option writer's delta and gamma at the given public market states.

    Args:
        book: Contracts, schedules, and individual model assignments.
        greeks: Heston price-derivative grid.
        pricing: Calibrated extensions used by the corresponding hedgers.
        spot: Underlying spot by market.
        annual_ewma: Observable annual return variance by market.
        garch_state: Next-hour conditional variance per market, when fitted.
        tau: Remaining years per contract.
        physical: Reference level for mapping physical to pricing variance.
        design: Variance floor and actual execution commission.

    Returns:
        Long-option delta and gamma arrays indexed by market and hedger.
    """
    params = greeks.params
    floor_state = np.maximum(annual_ewma, design.variance_floor)
    variance = (params.initial_variance / physical.theta) * floor_state
    strikes = book.strike
    index = book.option_index
    bs_variance = mean_variance(tau, variance[:, None], params)
    _, bs_delta, bs_gamma = black_scholes(spot[:, None], strikes, tau, bs_variance)
    h_delta, h_log_gamma = greeks.evaluate(
        np.log(spot[:, None] / strikes), tau, variance[:, None]
    )
    delta = np.where(book.uses_heston, h_delta[:, index], bs_delta[:, index])
    gamma = np.where(
        book.uses_heston, h_log_gamma[:, index] / spot[:, None], bs_gamma[:, index]
    )

    def assign(
        model: str, rows: np.ndarray, model_delta: np.ndarray, model_gamma: np.ndarray
    ) -> None:
        """Assign derivative values only to hedgers who use the selected model."""
        mask = book.model_masks[model][rows]
        delta[rows] = np.where(mask, model_delta, delta[rows])
        gamma[rows] = np.where(mask, model_gamma, gamma[rows])

    leland_rows = book.model_masks["Leland"].any(axis=1)
    if leland_rows.any():
        _, model_delta, model_gamma = leland(
            spot[leland_rows, None],
            strikes[index],
            tau[index],
            bs_variance[leland_rows][:, index],
            book.cadence * DT,
            design.fee,
        )
        assign("Leland", leland_rows, model_delta, model_gamma)
    if pricing is not None and garch_state is not None:
        anchor = mean_variance(tau, np.asarray(params.initial_variance), params)
        merton_rows = book.model_masks["Merton"].any(axis=1)
        if merton_rows.any():
            _, model_delta, model_gamma = merton(
                spot[merton_rows, None], strikes, tau, pricing.merton
            )
            assign("Merton", merton_rows, model_delta[:, index], model_gamma[:, index])
        bates_rows = book.model_masks["Bates"].any(axis=1)
        if bates_rows.any():
            bates_spot = spot[bates_rows, None]
            bates_var = (
                pricing.bates.params.initial_variance / physical.theta
            ) * floor_state[bates_rows, None]
            model_delta, scaled_gamma = pricing.bates.evaluate(
                np.log(bates_spot / strikes), tau, bates_var
            )
            assign(
                "Bates",
                bates_rows,
                model_delta[:, index],
                scaled_gamma[:, index] / bates_spot,
            )
        garch_rows = book.model_masks["BS + GARCH"].any(axis=1)
        if garch_rows.any():
            forecast = pricing.garch.forecast_average(
                garch_state[garch_rows, None], tau
            )
            garch_var = anchor * forecast / pricing.garch.unconditional
            _, model_delta, model_gamma = black_scholes(
                spot[garch_rows, None], strikes, tau, garch_var
            )
            assign(
                "BS + GARCH", garch_rows, model_delta[:, index], model_gamma[:, index]
            )
        ml_rows = book.model_masks["BS + ML"].any(axis=1)
        if ml_rows.any():
            ml_variance = pricing.ml.variance * bs_variance[ml_rows] / anchor
            _, model_delta, model_gamma = corrected_bs(
                spot[ml_rows, None], strikes, tau, ml_variance, pricing.ml
            )
            assign("BS + ML", ml_rows, model_delta[:, index], model_gamma[:, index])
    return delta - book.put, gamma


def simulate(
    block: int,
    seed: np.random.SeedSequence,
    physical: Physical,
    greeks: HestonGreeks,
    book: MarketBook,
    design: Design = DESIGN,
    retain: bool = False,
    pricing: ExtendedPricing | None = None,
    audit: bool = False,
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
        audit: Record cap binding and gamma at the common BS pre-shock state.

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
    if pricing is None and np.isin(book.hedge_model, ADDITIONAL_ARMS).any():
        raise ValueError(
            "The additional market arms require fitted pricing parameters."
        )
    garch_state = (
        np.full(markets, pricing.garch.unconditional) if pricing is not None else None
    )
    if audit:
        bs_indices = dict(
            zip(book.liquidity[book.label == "BS"], np.flatnonzero(book.label == "BS"))
        )
        if any(depth_value not in bs_indices for depth_value in book.liquidity):
            raise ValueError("Gamma auditing requires a BS market at each depth.")
        reference = np.array(
            [bs_indices[depth_value] for depth_value in book.liquidity]
        )
        state_matched_gamma = np.empty(markets)
        live_scaled_gamma = np.empty(markets)
        capped_hours = np.zeros(markets, dtype=int)
        capped_post_shock = np.zeros(markets, dtype=int)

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
        delta, gamma = hedge_greeks(
            book, greeks, pricing, spot, realized, garch_state, tau, physical, design
        )
        signed_gamma = -contracts * gamma.sum(axis=1)
        if step == design.burn:
            gamma_at_shock[:] = signed_gamma
            if audit:
                common_spot = spot[reference]
                _, common_gamma = hedge_greeks(
                    book,
                    greeks,
                    pricing,
                    common_spot,
                    realized[reference],
                    garch_state[reference] if garch_state is not None else None,
                    tau,
                    physical,
                    design,
                )
                state_matched_gamma[:] = (
                    -contracts * common_gamma.sum(axis=1) * common_spot * 0.01
                )
                live_scaled_gamma[:] = signed_gamma * spot * 0.01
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
        if pricing is not None and garch_state is not None:
            garch_state = pricing.garch.update(garch_state, log_return)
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
        if audit and offset >= 0:
            limit_hit = np.abs(orders.sum(axis=1)) > depth * design.return_band
            capped_hours += limit_hit
            if offset < design.window:
                capped_post_shock += limit_hit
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
    if audit:
        for index, row in enumerate(rows):
            row.update(
                gamma_live_btc_per_pct=float(live_scaled_gamma[index]),
                gamma_common_btc_per_pct=float(state_matched_gamma[index]),
                capped_after_burn=int(capped_hours[index]),
                capped_in_window=int(capped_post_shock[index]),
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
            "uses_leland": book.label == "Leland",
            "hedge_strike": book.strike[idx],
            "hedge_maturity_years": book.maturity[idx],
            "hedge_is_put": book.put,
            "hedge_contracts_btc": np.repeat(-contracts, HEDGERS),
            "hedge_model": book.hedge_model,
        }
        if retain
        else {}
    )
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
