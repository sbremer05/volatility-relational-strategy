"""Cox-Ross-Rubinstein pricing for American calls with a continuous dividend yield."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from options.black_scholes import bs_greeks, bs_price, implied_vol


def _early_exercise_is_impossible_in_tree(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    volatility: float,
    steps: int,
) -> bool:
    if dividend <= 0 and rate >= 0:
        return True
    if maturity <= 0 or rate <= 0 or dividend <= 0:
        return False
    dt = maturity / steps
    highest_tree_spot = spot * np.exp(volatility * np.sqrt(dt) * steps)
    dividend_carry = -np.expm1(-dividend * dt)
    strike_carry = -np.expm1(-rate * dt)
    return highest_tree_spot * dividend_carry <= strike * strike_carry


@lru_cache(maxsize=262_144)
def american_call_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    volatility: float,
    *,
    steps: int = 101,
) -> float:
    """Price an American call with a CRR tree and a low-vol moment-matched fallback."""
    if not all(
        np.isfinite(value)
        for value in (spot, strike, maturity, rate, dividend, volatility)
    ):
        return float("nan")
    if spot <= 0 or strike <= 0 or steps < 1:
        raise ValueError("spot, strike, and steps must be positive")
    if maturity <= 0:
        return max(spot - strike, 0.0)
    sigma = max(float(volatility), 1e-8)
    if _early_exercise_is_impossible_in_tree(
        spot, strike, maturity, rate, dividend, sigma, steps
    ):
        return float(
            bs_price(spot, strike, maturity, rate, dividend, sigma, "C")
        )

    dt = maturity / steps
    up_log = sigma * np.sqrt(dt)
    up = np.exp(up_log)
    down = 1.0 / up
    denominator = up - down
    probability = (np.exp((rate - dividend) * dt) - down) / denominator
    if not 0.0 <= probability <= 1.0:
        forward_growth = np.exp((rate - dividend) * dt)
        relative_std = np.sqrt(np.expm1(sigma * sigma * dt))
        up = forward_growth * (1.0 + relative_std)
        down = forward_growth * (1.0 - relative_std)
        probability = 0.5
        up_log = np.log(up)
        down_log = np.log(down)
    else:
        down_log = -up_log

    discount = np.exp(-rate * dt)
    nodes = np.arange(steps + 1)
    terminal_spot = spot * np.exp(nodes * up_log + (steps - nodes) * down_log)
    values = np.maximum(terminal_spot - strike, 0.0)
    for level in range(steps - 1, -1, -1):
        values = discount * (
            probability * values[1 : level + 2]
            + (1.0 - probability) * values[: level + 1]
        )
        nodes = np.arange(level + 1)
        node_spot = spot * np.exp(nodes * up_log + (level - nodes) * down_log)
        values = np.maximum(values, node_spot - strike)
    return float(values[0])


@lru_cache(maxsize=65_536)
def american_call_implied_vol(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    *,
    steps: int = 101,
    iterations: int = 5,
) -> float:
    """Infer volatility by correcting European IV for the tree's early-exercise premium."""
    european_iv = float(
        implied_vol(price, spot, strike, maturity, rate, dividend, "C")
    )
    if not np.isfinite(european_iv):
        return _american_iv_bisection(
            price, spot, strike, maturity, rate, dividend, steps=steps
        )
    if _early_exercise_is_impossible_in_tree(
        spot, strike, maturity, rate, dividend, european_iv, steps
    ):
        return european_iv

    volatility = european_iv
    for _ in range(iterations):
        american_value = american_call_price(
            spot, strike, maturity, rate, dividend, volatility, steps=steps
        )
        european_value = float(
            bs_price(spot, strike, maturity, rate, dividend, volatility, "C")
        )
        equivalent_european_price = price - max(
            0.0, american_value - european_value
        )
        updated = float(
            implied_vol(
                equivalent_european_price,
                spot,
                strike,
                maturity,
                rate,
                dividend,
                "C",
            )
        )
        if not np.isfinite(updated):
            return _american_iv_bisection(
                price, spot, strike, maturity, rate, dividend, steps=steps
            )
        if abs(updated - volatility) <= 1e-7:
            return updated
        volatility = updated

    residual = american_call_price(
        spot, strike, maturity, rate, dividend, volatility, steps=steps
    ) - price
    if abs(residual) > max(0.005, abs(price) * 1e-4):
        return _american_iv_bisection(
            price, spot, strike, maturity, rate, dividend, steps=steps
        )
    return volatility


def _american_iv_bisection(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    *,
    steps: int,
) -> float:
    if (
        not np.isfinite(price)
        or maturity <= 0
        or price < max(spot - strike, 0.0)
        or price > spot
    ):
        return float("nan")
    lower, upper = 1e-4, 5.0
    lower_price = american_call_price(
        spot, strike, maturity, rate, dividend, lower, steps=steps
    )
    upper_price = american_call_price(
        spot, strike, maturity, rate, dividend, upper, steps=steps
    )
    if price < lower_price or price > upper_price:
        return float("nan")
    for _ in range(32):
        middle = 0.5 * (lower + upper)
        middle_price = american_call_price(
            spot, strike, maturity, rate, dividend, middle, steps=steps
        )
        if middle_price > price:
            upper = middle
        else:
            lower = middle
    return 0.5 * (lower + upper)


@lru_cache(maxsize=65_536)
def american_call_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    volatility: float,
    *,
    steps: int = 101,
) -> dict[str, float]:
    """Return finite-difference Greeks in the same units as ``bs_greeks``."""
    if maturity <= 0 or _early_exercise_is_impossible_in_tree(
        spot, strike, maturity, rate, dividend, volatility, steps
    ):
        return bs_greeks(
            spot, strike, maturity, rate, dividend, volatility, "C"
        )

    price = american_call_price(
        spot, strike, maturity, rate, dividend, volatility, steps=steps
    )
    spot_step = max(spot * 1e-4, 1e-4)
    up_spot = american_call_price(
        spot + spot_step, strike, maturity, rate, dividend, volatility, steps=steps
    )
    down_spot = american_call_price(
        spot - spot_step, strike, maturity, rate, dividend, volatility, steps=steps
    )
    delta = (up_spot - down_spot) / (2.0 * spot_step)
    gamma = (up_spot - 2.0 * price + down_spot) / (spot_step**2)

    vol_step = max(1e-4, volatility * 1e-3)
    up_vol = american_call_price(
        spot,
        strike,
        maturity,
        rate,
        dividend,
        volatility + vol_step,
        steps=steps,
    )
    down_vol = american_call_price(
        spot,
        strike,
        maturity,
        rate,
        dividend,
        max(volatility - vol_step, 1e-8),
        steps=steps,
    )
    vega = (up_vol - down_vol) / (
        volatility + vol_step - max(volatility - vol_step, 1e-8)
    )

    time_step = min(1.0 / 365.0, maturity / 2.0)
    shorter = american_call_price(
        spot,
        strike,
        maturity - time_step,
        rate,
        dividend,
        volatility,
        steps=steps,
    )
    longer = american_call_price(
        spot,
        strike,
        maturity + time_step,
        rate,
        dividend,
        volatility,
        steps=steps,
    )
    theta_year = (shorter - longer) / (2.0 * time_step)

    rate_step = 1e-4
    higher_rate = american_call_price(
        spot,
        strike,
        maturity,
        rate + rate_step,
        dividend,
        volatility,
        steps=steps,
    )
    lower_rate = american_call_price(
        spot,
        strike,
        maturity,
        rate - rate_step,
        dividend,
        volatility,
        steps=steps,
    )
    rho = (higher_rate - lower_rate) / (2.0 * rate_step)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vega_pt": vega / 100.0,
        "theta_year": theta_year,
        "theta_day": theta_year / 365.0,
        "rho": rho,
    }
