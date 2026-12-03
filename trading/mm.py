"""Passive option quote construction for the minute-bar simulator."""

from __future__ import annotations

from trading.signal import make_volatility_market


def mm_quote(timestamp, row, inv_frac, scale_factor, cfg):
    """Return forecast-centered bid/ask vol levels for a passive call market."""
    market = make_volatility_market(
        timestamp,
        row,
        inv_frac,
        scale_factor,
        cfg,
    )
    return {
        "bid_vol": market.bid_vol,
        "ask_vol": market.ask_vol,
        "center_vol": market.center_vol,
        "half_spread": market.half_spread,
    }
