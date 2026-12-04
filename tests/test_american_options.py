import pytest

from options.american import (
    american_call_greeks,
    american_call_implied_vol,
    american_call_price,
)
from options.black_scholes import bs_price


def test_american_call_matches_european_without_dividends():
    american = american_call_price(100, 100, 0.5, 0.04, 0.0, 0.25)
    european = bs_price(100, 100, 0.5, 0.04, 0.0, 0.25, "C")

    assert american == pytest.approx(european)


def test_american_atm_call_skips_tree_when_no_tree_node_can_exercise_early():
    args = (100, 100, 45 / 365, 0.04, 0.01, 0.25)
    american = american_call_price(*args)
    european = bs_price(*args, "C")

    assert american == pytest.approx(european)


def test_american_tree_results_are_cached_for_repeated_inputs():
    args = (100, 100, 0.5, 0.04, 0.02, 0.25)
    hits_before = american_call_price.cache_info().hits

    american_call_price(*args)
    american_call_price(*args)

    assert american_call_price.cache_info().hits > hits_before


def test_american_tree_handles_low_volatility_with_large_carry():
    price = american_call_price(100, 5, 1.0, 0.01, 0.2, 1e-4)

    assert price == pytest.approx(95.0)


def test_american_iv_fallback_handles_deep_itm_early_exercise_price():
    args = (100, 5, 1.0, 0.01, 0.2)
    american_price = american_call_price(*args, 0.25)

    recovered = american_call_implied_vol(american_price, *args)

    assert recovered > 0


def test_american_call_price_and_greeks_include_early_exercise_value():
    args = (100, 90, 0.75, 0.04, 0.06, 0.25)
    american = american_call_price(*args)
    european = bs_price(*args, "C")
    greeks = american_call_greeks(*args)

    assert american >= european
    assert greeks["price"] == pytest.approx(american)
    assert greeks["delta"] > 0
    assert greeks["vega"] > 0


def test_american_implied_vol_recovers_tree_price_volatility():
    args = (100, 100, 0.4, 0.04, 0.025)
    market_price = american_call_price(*args, 0.32)

    recovered = american_call_implied_vol(market_price, *args)

    assert recovered == pytest.approx(0.32, abs=2e-4)
