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
