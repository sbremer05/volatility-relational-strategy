"""
Forecast distribution + market IV -> trade side and confidence-scaled size.
y = log annualized realized variance over next h days ~ Student-t(loc, scale, df); vol = exp(y/2).
P(RV > IV+m) = P(y > ln((IV+m)^2)). Confidence c == comparing IV to the (1-c) quantile, so the probability rule is the
same as "IV lies outside our confidence band"; the band (q10..q90 vol) is also usable as a two-sided vol quote
(bid vol / ask vol) whose width is our uncertainty.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from trading.config import TradingConfig


@dataclass
class Signal:
    date: pd.Timestamp
    side: int
    p_long: float
    p_short: float
    conf_needed: float
    size_scale: float
    fair_vol: float
    vol_lo: float
    vol_hi: float
    iv: float
    half_spread: float
    scale_used: float
    reason: str = ""


@dataclass
class VolatilityMarket:
    date: pd.Timestamp
    center_vol: float
    bid_vol: float
    ask_vol: float
    half_spread: float
    vol_lo: float
    vol_hi: float
    iv: float
    scale_used: float


def make_volatility_market(
    date,
    row,
    inv_frac: float,
    scale_factor: float,
    cfg: TradingConfig,
) -> VolatilityMarket:
    """Build two volatility quotes from the forecast median and predictive interval."""
    loc = float(row["loc"])
    scale = float(row["scale"]) * scale_factor
    df = float(row["df"])
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(df) or df <= 0:
        raise ValueError("forecast scale and degrees of freedom must be finite and positive")
    if cfg.uncertainty_multiplier < 0 or cfg.min_quote_half_spread_vol_pts < 0:
        raise ValueError("quote width settings must be non-negative")

    center = vol_quantile(loc, scale, df, 0.5)
    vol_lo = vol_quantile(loc, scale, df, 0.1)
    vol_hi = vol_quantile(loc, scale, df, 0.9)
    half_spread = max(
        cfg.min_quote_half_spread_vol_pts / 100.0,
        cfg.uncertainty_multiplier * (vol_hi - vol_lo) / 2.0,
    )
    center -= cfg.inventory_skew * inv_frac * half_spread
    return VolatilityMarket(
        date=pd.Timestamp(date),
        center_vol=center,
        bid_vol=max(center - half_spread, 1e-4),
        ask_vol=center + half_spread,
        half_spread=half_spread,
        vol_lo=vol_lo,
        vol_hi=vol_hi,
        iv=float(row["iv"]) if np.isfinite(row["iv"]) else float("nan"),
        scale_used=scale_factor,
    )


def calibration_factor(bp: pd.DataFrame, pos: int, h: int, cfg: TradingConfig) -> float:
    """
    Leak-free multiplier on predictive scale so the central `calib_target` interval covers ~target (uses rows j <= pos-h only).
    """
    if cfg.interval_scale != "auto":
        return float(cfg.interval_scale)
    
    j1 = pos - h + 1
    if j1 < cfg.calib_min_obs:
        return 1.0
    
    sub = bp.iloc[max(0, j1 - cfg.calib_lookback):j1]
    sub = sub[sub["y"].notna()]
    if len(sub) < cfg.calib_min_obs:
        return 1.0
    
    z = ((sub["y"] - sub["loc"]) / sub["scale"]).abs().to_numpy()
    tq = stats.t.ppf(0.5 + cfg.calib_target / 2, sub["df"].to_numpy())

    return float(np.clip(np.quantile(z, cfg.calib_target) / np.median(tq), 0.4, 1.5))


def vol_quantile(loc, scale, df, q) -> float:
    return float(np.exp(0.5 * (loc + scale * stats.t.ppf(q, df))))


def make_signal(date, row, iv: float, half_spread: float, inv_frac: float, c: float, cfg: TradingConfig) -> Signal:
    """
    inv_frac in [-1,1] = net vega / cap (+ long). Long inventory makes more longs harder and shorts easier.
    """
    loc, scale, df = float(row["loc"]), float(row["scale"]) * c, float(row["df"])
    m = half_spread + cfg.margin_vol_pts / 100.0
    p_long = float(stats.t.sf((np.log((iv + m) ** 2) - loc) / scale, df))
    p_short = float(stats.t.cdf((np.log(max(iv - m, 1e-4) ** 2) - loc) / scale, df))
    sd2 = scale ** 2 * (df / (df - 2.0) if df > 2.2 else 1.1)
    fair = float(np.exp(0.5 * (loc + 0.5 * sd2)))
    lo, hi = vol_quantile(loc, scale, df, 0.10), vol_quantile(loc, scale, df, 0.90)
    conf_l = min(cfg.conf_long + cfg.inventory_skew * inv_frac, 0.99)
    conf_s = min(cfg.conf_short - cfg.inventory_skew * inv_frac, 0.99)
    side, need, size, why = 0, float("nan"), 0.0, "no edge"

    if cfg.strategy == "prob":
        if p_long >= conf_l and p_long >= p_short:
            side, need, size, why = 1, conf_l, (p_long - conf_l) / (1 - conf_l), "P(RV>IV) high"
        elif p_short >= conf_s:
            side, need, size, why = -1, conf_s, (p_short - conf_s) / (1 - conf_s), "P(RV<IV) high"
    elif cfg.strategy == "point":
        if fair > (iv + m) * (1 + cfg.point_delta):
            side, size, why = 1, 1.0, "point fcst > IV"
        elif fair < (iv - m) * (1 - cfg.point_delta):
            side, size, why = -1, 1.0, "point fcst < IV"
    elif cfg.strategy == "always_long":
        side, size, why = 1, 1.0, "benchmark"
    elif cfg.strategy == "always_short":
        side, size, why = -1, 1.0, "benchmark"
    else:
        raise ValueError(cfg.strategy)
    
    size = float(np.clip(size, cfg.min_size_scale, 1.0)) if side else 0.0
    return Signal(pd.Timestamp(date), side, p_long, p_short, need, size, fair, lo, hi, iv, m, c, why)
