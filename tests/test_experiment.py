"""Regression checks for numerical and economic contracts (OpenAI Codex)."""

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.calibration import fit_physical, read_spot
from src.config import DESIGN, HEDGERS, INITIAL_ARMS, TRADERS
from src.forecasts import Garch, PriceCorrection, corrected_bs
from src.inference import holm, paired_mean
from src.market import (
    ExtendedPricing,
    build_book,
    clear_auction,
    simulate,
    synchronisation,
)
from src.options import (
    Heston,
    HestonFourier,
    HestonGreeks,
    Jumps,
    Merton,
    black_scholes,
    leland,
    merton,
)


class AuctionTests(unittest.TestCase):
    """Check execution and the treatment allocation before running inference."""

    def test_partial_fill_rations_only_majority_and_conserves_btc(self) -> None:
        orders = np.array([[8.0, 4.0, -3.0], [-8.0, -4.0, 3.0], [1.0, -1.0, 0.0]])
        fills, returns, provider = clear_auction(orders, np.full(3, 100.0), 0.03)
        np.testing.assert_allclose(fills, [[4, 2, -3], [-4, -2, 3], [1, -1, 0]])
        np.testing.assert_allclose(returns, [0.03, -0.03, 0])
        np.testing.assert_allclose(fills.sum(axis=1) + provider, 0)

    def test_mixed_pairs_preserve_contract_schedule_and_use_one_of_each_model(
        self,
    ) -> None:
        book = build_book(fit_physical(read_spot(Path("data/btc_spot_hourly.csv"))))
        self.assertEqual(len(book.option_index), HEDGERS)
        self.assertEqual(TRADERS, 200)
        for field in (book.option_index, book.put, book.cadence, book.phase):
            np.testing.assert_array_equal(field[::2], field[1::2])
        for market in book.uses_heston[book.label == "Mixed"]:
            np.testing.assert_array_equal(market[::2] ^ market[1::2], True)
        self.assertFalse(book.active[book.label == "Static"].any())

    def test_fixed_denominator_counts_constant_series_as_zero(self) -> None:
        up = np.arange(4.0)
        data = np.column_stack((up, 2 * up, -up, np.zeros(4)))[:, None, :]
        sync, constant = synchronisation(data)
        # Three nonconstant pairs contribute +1, -1, -1. The other three contribute zero.
        np.testing.assert_allclose(sync, [-1 / 6])
        np.testing.assert_array_equal(constant, [1])

    def test_leland_fills_match_bs_at_zero_fee_and_change_at_positive_fee(self) -> None:
        physical = fit_physical(read_spot(Path("data/btc_spot_hourly.csv")))
        greeks = HestonGreeks(0.26, 0.36, Heston(2.0, 0.22, 0.89, -0.43, 0.25))
        for fee in (0, DESIGN.fee):
            with self.subTest(fee=fee):
                design = replace(
                    DESIGN,
                    steps=100,
                    burn=20,
                    window=12,
                    validation_delay=28,
                    liquidity=(1.0,),
                    fee=fee,
                )
                book = build_book(physical, design, INITIAL_ARMS)
                result = simulate(
                    0,
                    np.random.SeedSequence(13),
                    physical,
                    greeks,
                    book,
                    design,
                    retain=True,
                )
                fills = result.paths["fills_btc"][:, :, -HEDGERS:]
                bs, leland_fills = (
                    fills[:, book.label == label, :] for label in ("BS", "Leland")
                )
                if fee == 0:
                    np.testing.assert_array_equal(leland_fills, bs)
                else:
                    self.assertGreater(np.max(np.abs(leland_fills - bs)), 1e-4)

    def test_expanded_market_models_feed_distinct_deltas_into_executed_trades(
        self,
    ) -> None:
        physical = fit_physical(read_spot(Path("data/btc_spot_hourly.csv")))
        params = Heston(2.0, 0.22, 0.89, -0.43, 0.25)
        jumps = Jumps(3.0, -0.08, 0.25)
        greeks = HestonGreeks(0.26, 0.36, params)
        advanced = ExtendedPricing(
            Merton(0.15, jumps),
            HestonGreeks(0.26, 0.36, params, jumps),
            Garch(1.0e-6, 0.15, 0.83),
            PriceCorrection(0.18, (0.25, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0)),
        )
        design = replace(
            DESIGN, steps=100, burn=20, window=12, validation_delay=28, liquidity=(1.0,)
        )
        book = build_book(physical, design)
        result = simulate(
            0,
            np.random.SeedSequence(13),
            physical,
            greeks,
            book,
            design,
            retain=True,
            pricing=advanced,
        )
        fills = result.paths["fills_btc"][design.burn :, :, -HEDGERS:]
        bs = fills[:, book.label == "BS", :]
        for label in ("Merton", "Bates", "BS + GARCH", "BS + ML"):
            with self.subTest(model=label):
                selected = book.label == label
                self.assertGreater(float(np.abs(fills[:, selected, :]).sum()), 0)
                self.assertGreater(
                    float(np.max(np.abs(fills[:, selected, :] - bs))), 1e-4
                )
                np.testing.assert_array_equal(
                    result.paths["hedge_model"][selected], label
                )


class OptionTests(unittest.TestCase):
    """Check Greeks against differentiated prices and the simulation grid."""

    def test_leland_uplift_uses_round_trip_fee_and_hourly_cadence(self) -> None:
        spot = strike = np.array(100.0)
        tau, variance = np.array(0.2), np.array(0.25)
        cadence = np.array([1 / 8_760, 2 / 8_760])
        one_way_fee = 0.001
        prices, delta, gamma = leland(spot, strike, tau, variance, cadence, one_way_fee)
        # Expected cost per dollar of turnover is twice the one-way commission.
        adjusted = variance + 2 * one_way_fee * np.sqrt(2 / np.pi) * np.sqrt(
            variance / cadence
        )
        expected = black_scholes(spot, strike, tau, adjusted)
        np.testing.assert_allclose((prices, delta, gamma), expected)
        self.assertGreater(prices[0], prices[1])

    def test_black_scholes_gamma_matches_price_curvature(self) -> None:
        spot = np.array([100.0, 105.0])
        strike, tau, variance = np.array(100.0), np.array(0.20), np.array(0.25)
        eps = 0.01
        center, delta, gamma = black_scholes(spot, strike, tau, variance)
        high = black_scholes(spot + eps, strike, tau, variance)[0]
        low = black_scholes(spot - eps, strike, tau, variance)[0]
        np.testing.assert_allclose((high - low) / (2 * eps), delta, atol=1e-7)
        np.testing.assert_allclose((high + low - 2 * center) / eps**2, gamma, atol=1e-7)

    def test_heston_price_delta_gamma_and_grid_agree(self) -> None:
        params = Heston(2.0, 0.22, 0.89, -0.43, 0.25)
        exact = HestonFourier()
        strike = 100.0
        tau, variance = np.array(88 / 365), np.array(0.25)
        spot = np.array([90.0, 100.0, 108.0])
        price, delta, scaled_gamma = exact.evaluate(
            np.log(spot / strike), tau, variance, params
        )
        eps = 0.01
        high, high_delta, _ = exact.evaluate(
            np.log((spot + eps) / strike), tau, variance, params
        )
        low, low_delta, _ = exact.evaluate(
            np.log((spot - eps) / strike), tau, variance, params
        )
        self.assertAlmostEqual(price[1] * spot[1], 9.3339929098, places=7)
        np.testing.assert_allclose(
            (high * (spot + eps) - low * (spot - eps)) / (2 * eps), delta, atol=1e-7
        )
        np.testing.assert_allclose(
            (high_delta - low_delta) / (2 * eps), scaled_gamma / spot, atol=1e-7
        )
        lookup = HestonGreeks(0.045, 0.36, params)
        grid_delta, grid_gamma = lookup.evaluate(np.log(spot / strike), tau, variance)
        np.testing.assert_allclose(grid_delta, delta, atol=5e-4)
        np.testing.assert_allclose(grid_gamma, scaled_gamma, atol=3e-3)
        outside = np.array([0.85])
        _, expected, _ = exact.evaluate(outside, tau, variance, params)
        np.testing.assert_array_equal(
            lookup.evaluate(outside, tau, variance)[0], expected
        )

    def test_merton_without_jumps_reduces_to_bs(self) -> None:
        spot, strike, tau = (
            np.array([84.0, 100.0, 118.0]),
            np.array(100.0),
            np.array(0.27),
        )
        params = Merton(0.25, Jumps(0.0, -0.10, 0.31))
        np.testing.assert_allclose(
            merton(spot, strike, tau, params),
            black_scholes(spot, strike, tau, np.array(0.25)),
        )

    def test_bates_jump_factor_has_heston_limit_and_consistent_greeks(self) -> None:
        params = Heston(3.5, 0.32, 1.20, -0.30, 0.26)
        m = np.log(np.array([0.85, 1, 1.15]))
        tau, variance = np.array(0.29), np.array(0.25)
        zero = HestonFourier(jumps=Jumps(0.0, -0.06, 0.21))
        np.testing.assert_array_equal(
            zero.evaluate(m, tau, variance, params),
            HestonFourier().evaluate(m, tau, variance, params),
        )
        bates = HestonFourier(jumps=Jumps(2.0, -0.10, 0.27))
        spot = np.exp(m)
        premium, delta, gamma_s = bates.evaluate(m, tau, variance, params)
        self.assertTrue(np.all(premium > 0) and np.all(gamma_s > 0))
        h = 1e-4
        high, high_delta, _ = bates.evaluate(np.log(spot + h), tau, variance, params)
        low, low_delta, _ = bates.evaluate(np.log(spot - h), tau, variance, params)
        np.testing.assert_allclose(
            ((spot + h) * high - (spot - h) * low) / (2 * h), delta, atol=1e-7
        )
        np.testing.assert_allclose(
            (high_delta - low_delta) / (2 * h), gamma_s / spot, atol=1e-7
        )

    def test_bs_ml_correction_preserves_call_bounds_and_differentiates_the_price(
        self,
    ) -> None:
        strike, tau, variance = np.array(100.0), np.array(0.3), np.array(0.25)
        spot = np.array([75.0, 100.0, 125.0])
        correction = PriceCorrection(
            0.25, (0.25, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0)
        )
        value, delta, gamma = corrected_bs(spot, strike, tau, variance, correction)
        self.assertTrue(
            np.all(value >= np.maximum(spot - strike, 0)) and np.all(value <= spot)
        )
        self.assertTrue(np.all((0 <= delta) & (delta <= 1)) and np.all(gamma > 0))
        high = corrected_bs(spot + 0.01, strike, tau, variance, correction)[0]
        low = corrected_bs(spot - 0.01, strike, tau, variance, correction)[0]
        np.testing.assert_allclose((high - low) / 0.02, delta, atol=1e-7)
        np.testing.assert_allclose((high + low - 2 * value) / 0.01**2, gamma, atol=1e-7)


class ForecastTests(unittest.TestCase):
    """Check that volatility forecasts only use observed returns."""

    def test_garch_forecasts_are_one_step_ahead_and_aggregate_by_maturity(self) -> None:
        model = Garch(1e-6, 0.15, 0.80)
        variance = 3e-5
        returns = np.array([0.015, -0.003, 0.011])
        h1 = model.update(variance, returns[0])
        h2 = model.update(h1, returns[1])
        expected = np.array([variance, float(h1), float(h2)])
        np.testing.assert_allclose(model.forecast_path(returns, variance), expected)
        paths = model.unconditional + (
            variance - model.unconditional
        ) * 0.95 ** np.arange(24)
        np.testing.assert_allclose(
            model.forecast_average(variance, 24 / 8_760), np.asarray(paths.mean())
        )


class InferenceTests(unittest.TestCase):
    """Check multiple testing and the signs of the paired alternatives."""

    def test_holm_returns_monotone_adjustments_in_original_order(self) -> None:
        np.testing.assert_allclose(
            holm(np.array([0.04, 0.01, 0.03])), [0.06, 0.03, 0.06]
        )

    def test_paired_contrast_rejects_nonfinite_block_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite independent block values"):
            paired_mean(np.array([0.0, np.nan, 1.0]), "less", 41)

    def test_opposite_paired_alternatives_and_bootstrap_have_correct_direction(
        self,
    ) -> None:
        data = np.linspace(-2, -0.1, DESIGN.blocks)
        less = paired_mean(data, "less", 41)
        greater = paired_mean(data, "greater", 41)
        bootstrap = paired_mean(data, "less", 41, force_bootstrap=True)
        self.assertLess(less.pvalue, 0.05)
        self.assertGreater(greater.pvalue, 0.95)
        self.assertLess(bootstrap.ci_high, 0)
        self.assertLess(bootstrap.pvalue, 0.05)


if __name__ == "__main__":
    unittest.main()
