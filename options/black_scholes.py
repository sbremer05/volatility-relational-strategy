"""
Black-Scholes-Merton (European, continuous dividend yield q), fully vectorized.

kind: 'C' call, 'P' put, 'S' straddle (call + put, same strike/expiry). Arrays or scalars broadcast.

Conventions (all per ONE share; multiply by qty * 100 for contracts):
    price                  currency
    delta                  d price / d S
    gamma                  d delta / d S
    vega                   d price / d sigma           (sigma as decimal, 1.00 = 100 vol points)
    vega_pt                price change for +1 vol point (vega / 100)
    theta_year / theta_day d price / d t               (per year / per CALENDAR day = theta_year / 365)
    rho                    d price / d r               (per 1.00)

Expired / zero-vol edge cases (T <= 0): price = intrinsic, gamma = vega = theta = 0, and delta is the
step function (call: 1 if S > K else 0; put: -1 if S < K else 0). A straddle's delta at expiry is the sum.

Known limitation: SPY options are AMERICAN. European BS is accurate near the money and for calls (SPY pays
a small dividend), but deep-ITM puts carry an early-exercise premium that BS reads as inflated IV.
options/chain.py therefore takes IV from the OTM-side leg of each strike.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)
_KIND = {"C": 1, "P": -1, "S": 0}


def kind_to_sign(kind) -> np.ndarray:
    """
    'C' -> 1, 'P' -> -1, 'S' -> 0 (elementwise for arrays of strings).
    """
    arr = np.asarray(kind)
    if arr.dtype.kind in "iuf":
        return arr.astype(float)
    
    out = np.vectorize(lambda k: _KIND[str(k).upper()], otypes = [float])(arr)
    return out


def _pdf(x):
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _d1d2(S, K, T, r, q, sigma):
    Ts = np.maximum(T, 1e-12)
    sg = np.maximum(sigma, 1e-12)
    srt = sg * np.sqrt(Ts)
    d1 = (np.log(S / K) + (r - q + 0.5 * sg * sg) * Ts) / srt
    return d1, d1 - srt, srt


def _leg_price(S, K, T, r, q, sigma, cp):
    d1, d2, _ = _d1d2(S, K, T, r, q, sigma)
    return cp * (S * np.exp(-q * T) * ndtr(cp * d1) - K * np.exp(-r * T) * ndtr(cp * d2))


def bs_price(S, K, T, r, q, sigma, kind = "C"):
    S, K, T, r, q, sigma = np.broadcast_arrays(*[np.asarray(x, dtype = float) for x in (S, K, T, r, q, sigma)])
    cp = kind_to_sign(kind)
    live = T > 0
    intrinsic_c = np.maximum(S - K, 0.0)
    intrinsic_p = np.maximum(K - S, 0.0)
    intrinsic = np.where(cp == 1, intrinsic_c, np.where(cp == -1, intrinsic_p, intrinsic_c + intrinsic_p))

    with np.errstate(all = "ignore"):
        c = _leg_price(S, K, T, r, q, sigma, 1.0)
        p = _leg_price(S, K, T, r, q, sigma, -1.0)

    theo = np.where(cp == 1, c, np.where(cp == -1, p, c + p))
    out = np.where(live, theo, intrinsic)
    return out if out.ndim else float(out)


def _leg_greeks(S, K, T, r, q, sigma, cp):
    d1, d2, srt = _d1d2(S, K, T, r, q, sigma)
    eqt, ert = np.exp(-q * T), np.exp(-r * T)
    delta = cp * eqt * ndtr(cp * d1)
    gamma = eqt * _pdf(d1) / (S * srt)
    vega = S * eqt * _pdf(d1) * np.sqrt(np.maximum(T, 1e-12))
    theta = (-S * eqt * _pdf(d1) * np.maximum(sigma, 1e-12) / (2.0 * np.sqrt(np.maximum(T, 1e-12)))
             - cp * r * K * ert * ndtr(cp * d2) + cp * q * S * eqt * ndtr(cp * d1))
    rho = cp * K * T * ert * ndtr(cp * d2)
    return delta, gamma, vega, theta, rho


def bs_greeks(S, K, T, r, q, sigma, kind = "C") -> dict:
    """
    Dict of arrays: price, delta, gamma, vega, vega_pt, theta_year, theta_day, rho.
    """
    S, K, T, r, q, sigma = np.broadcast_arrays(*[np.asarray(x, dtype = float) for x in (S, K, T, r, q, sigma)])
    cp = kind_to_sign(kind)
    live = T > 0

    with np.errstate(all = "ignore"):
        dc, gc, vc, tc, rc = _leg_greeks(S, K, T, r, q, sigma, 1.0)
        dp, gp, vp, tp, rp = _leg_greeks(S, K, T, r, q, sigma, -1.0)

    pick = lambda c, p: np.where(cp == 1, c, np.where(cp == -1, p, c + p))
    delta, gamma, vega, theta, rho = pick(dc, dp), pick(gc, gp), pick(vc, vp), pick(tc, tp), pick(rc, rp)

    # expired: step-function delta, everything else zero
    step_c = np.where(S > K, 1.0, 0.0)
    step_p = np.where(S < K, -1.0, 0.0)
    delta_exp = np.where(cp == 1, step_c, np.where(cp == -1, step_p, step_c + step_p))
    zero = np.zeros_like(delta)
    out = {
        "price": bs_price(S, K, T, r, q, sigma, kind),
        "delta": np.where(live, delta, delta_exp),
        "gamma": np.where(live, gamma, zero),
        "vega": np.where(live, vega, zero),
        "theta_year": np.where(live, theta, zero),
        "rho": np.where(live, rho, zero),
    }

    out["vega_pt"] = out["vega"] / 100.0
    out["theta_day"] = out["theta_year"] / 365.0
    return out


def implied_vol(price, S, K, T, r, q, kind = "C", lo: float = 1e-4, hi: float = 5.0, iters: int = 80):
    """
    Vectorized bisection. Returns NaN where the price is outside the no-arbitrage range [BS(lo), BS(hi)],
    where T <= 0, or where inputs are NaN. Price is monotone increasing in sigma for calls, puts and straddles.
    """
    price, S, K, T, r, q = np.broadcast_arrays(*[np.asarray(x, dtype = float) for x in (price, S, K, T, r, q)])
    kind_arr = np.broadcast_to(np.asarray(kind), price.shape)
    a = np.full(price.shape, lo, dtype = float)
    b = np.full(price.shape, hi, dtype = float)
    p_lo = bs_price(S, K, T, r, q, a, kind_arr)
    p_hi = bs_price(S, K, T, r, q, b, kind_arr)
    bad = ~np.isfinite(price) | ~np.isfinite(S) | (T <= 0) | (price < p_lo) | (price > p_hi)

    for _ in range(iters):
        m = 0.5 * (a + b)
        pm = bs_price(S, K, T, r, q, m, kind_arr)
        above = pm > price
        b = np.where(above, m, b)
        a = np.where(above, a, m)
        
    out = np.where(bad, np.nan, 0.5 * (a + b))
    return out if out.ndim else float(out)


def forward(S, r, q, T):
    return np.asarray(S, dtype = float) * np.exp((np.asarray(r, dtype = float) - np.asarray(q, dtype = float)) * np.asarray(T, dtype = float))
