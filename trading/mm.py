"""
Passive volatility market-maker quote logic (no directional delta view; delta is hedged with shares).

Quote = a two-sided VOL market (bid vol / ask vol) around the market's own mid IV:
  center    = market mid IV + w * (model fair vol - 30d IV)  - inventory_skew * inventory * half_width      (w defaults to 0)
  half_w    = market half-spread * mult,   mult = clip( (forecast scale_t / trailing median scale)^gamma, min, max )
  ask side  gets EXTRA width (mm_ask_mult-1) x (u-1) only when uncertainty is above normal: selling vol (short gamma, fat right
            tail) needs more compensation in stress, but at normal uncertainty both sides sit symmetrically at the touch.
So the forecast distribution WIDENS the window when the model is unusually uncertain and NARROWS it (steps inside the market)
when unusually certain; at normal uncertainty we simply sit at the touch.

Fill model (daily snapshots cannot see order flow): an inside-or-at-touch quote is hit with probability `mm_fill_prob`
(more likely when improving the market); a quote that crosses the opposite market side is a TAKER fill at that market price.
Quotes outside the market never fill. This is an ASSUMPTION, not an estimate of real flow or queue position.
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def forecast_fair_vol(row, c: float = 1.0) -> float:
    loc, scale, df = float(row["loc"]), float(row["scale"]) * c, float(row["df"])
    sd2 = scale ** 2 * (df / (df - 2.0) if df > 2.2 else 1.1)
    return float(np.exp(0.5 * (loc + 0.5 * sd2)))


def relative_uncertainty(bp, pos: int, cfg) -> float:
    """scale_t / median of PREVIOUS scales (strictly before pos; no look-ahead). 1.0 until enough history."""
    hist = bp["scale"].iloc[max(0, pos - 504):pos].dropna()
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
    mult = float(np.clip(u ** cfg.mm_width_gamma, cfg.mm_width_min_mult, cfg.mm_width_max_mult))
    center = mid + cfg.mm_model_weight * (forecast_fair_vol(row, c) - float(row["iv"]))
    center -= cfg.mm_inventory_skew * inv_frac * hs * mult
    return dict(center_vol=center, bid_vol=max(center - hs * mult, 1e-3), ask_vol=center + hs * mult * (1.0 + (cfg.mm_ask_mult - 1.0) * float(np.clip(u - 1.0, 0.0, 3.0))),
                mkt_bid_iv=q.iv_bid, mkt_ask_iv=q.iv_ask, mkt_mid_iv=mid, hs=hs, mult=mult, u=u, inv=inv_frac)


def passive_fill(quote, side: int, date, cfg):
    """Returns (filled, fill_vol, taker). side +1 = our bid is hit (we buy vol), -1 = our ask is lifted (we sell vol)."""
    adv = cfg.mm_adverse_vol_pts / 100.0
    if side > 0:
        px, touch, opp = quote["bid_vol"], quote["mkt_bid_iv"], quote["mkt_ask_iv"]
        if px >= opp:
            return True, opp, True                        # marketable: lift the offer
        if px < touch:
            return False, px, False                       # outside the market
        improve = (px - touch) / max(quote["hs"], 1e-6)
        p = min(1.0, cfg.mm_fill_prob * (1.0 + improve))
        vol = px + adv                                    # paying up = worse
    else:
        px, touch, opp = quote["ask_vol"], quote["mkt_ask_iv"], quote["mkt_bid_iv"]
        if px <= opp:
            return True, opp, True
        if px > touch:
            return False, px, False
        improve = (touch - px) / max(quote["hs"], 1e-6)
        p = min(1.0, cfg.mm_fill_prob * (1.0 + improve))
        vol = px - adv
    rng = np.random.default_rng([cfg.mm_seed, int(date.value // 86_400_000_000_000) % (2 ** 31), 0 if side > 0 else 1])
    return bool(rng.random() < p), vol, False
