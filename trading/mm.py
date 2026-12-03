"""Passive volatility market-maker quote logic for historical simulations."""

from __future__ import annotations

import numpy as np


def forecast_fair_vol(row, c: float = 1.0) -> float:
    loc, scale, df = float(row["loc"]), float(row["scale"]) * c, float(row["df"])
    sd2 = scale**2 * (df / (df - 2.0) if df > 2.2 else 1.1)
    return float(np.exp(0.5 * (loc + 0.5 * sd2)))


def relative_uncertainty(bp, pos: int, cfg) -> float:
    """Scale at pos divided by the median of prior scales; never uses future rows."""
    hist = bp["scale"].iloc[max(0, pos - 504) : pos].dropna()
    if len(hist) < cfg.mm_ref_obs:
        return 1.0
    return float(bp["scale"].iloc[pos] / hist.median())


def mm_quote(row, bp, pos, q, inv_frac: float, c: float, cfg):
    if not (np.isfinite(q.iv_bid) and np.isfinite(q.iv_ask)) or q.iv_ask <= q.iv_bid:
        return None
    mid = 0.5 * (q.iv_bid + q.iv_ask)
    hs = 0.5 * (q.iv_ask - q.iv_bid)
    if 2 * hs * 100 > cfg.max_spread_vol_pts:
        return None
    u = relative_uncertainty(bp, pos, cfg)
    if u > cfg.mm_pull_u:
        return None
    mult = float(np.clip(u**cfg.mm_width_gamma, cfg.mm_width_min_mult, cfg.mm_width_max_mult))
    center = mid + cfg.mm_model_weight * (forecast_fair_vol(row, c) - float(row["iv"]))
    center -= cfg.mm_inventory_skew * inv_frac * hs * mult
    ask_width = 1.0 + (cfg.mm_ask_mult - 1.0) * float(np.clip(u - 1.0, 0.0, 3.0))
    return {
        "center_vol": center,
        "bid_vol": max(center - hs * mult, 1e-3),
        "ask_vol": center + hs * mult * ask_width,
        "mkt_bid_iv": q.iv_bid,
        "mkt_ask_iv": q.iv_ask,
        "mkt_mid_iv": mid,
        "hs": hs,
        "mult": mult,
        "u": u,
        "inv": inv_frac,
    }


def passive_fill(quote, side: int, date, cfg):
    """Return (filled, fill_vol, taker) for a simulated passive quote."""
    adv = cfg.mm_adverse_vol_pts / 100.0
    if side > 0:
        px, touch, opp = quote["bid_vol"], quote["mkt_bid_iv"], quote["mkt_ask_iv"]
        if px >= opp:
            return True, opp, True
        if px < touch:
            return False, px, False
        improve = (px - touch) / max(quote["hs"], 1e-6)
        p = min(1.0, cfg.mm_fill_prob * (1.0 + improve))
        vol = px + adv
    else:
        px, touch, opp = quote["ask_vol"], quote["mkt_ask_iv"], quote["mkt_bid_iv"]
        if px <= opp:
            return True, opp, True
        if px > touch:
            return False, px, False
        improve = (touch - px) / max(quote["hs"], 1e-6)
        p = min(1.0, cfg.mm_fill_prob * (1.0 + improve))
        vol = px - adv
    rng = np.random.default_rng(
        [
            cfg.mm_seed,
            int(date.value // 86_400_000_000_000) % (2**31),
            0 if side > 0 else 1,
        ]
    )
    return bool(rng.random() < p), vol, False
