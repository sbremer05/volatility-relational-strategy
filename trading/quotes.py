"""
Quote sources for single call options. Both give: candidates(date, spot) -> (key, half_spread_vol) | None ; get(date, key) -> Quote | None
 * SyntheticQuotes: Black-Scholes (options.black_scholes) at the day's 30d SPY IV +/- half-spread. A model, not historical prices.
 * RealQuotes: Bloomberg bid/ask from options.chain.build_chain (smile IV, our Greeks); select_call picks the call nearest the forward.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from options.black_scholes import bs_greeks, bs_price, forward
from options.chain import select_call


@dataclass
class Quote:
    key: object
    K: float
    expiry: pd.Timestamp
    bid: float
    ask: float
    mid: float
    iv: float
    spot: float
    r: float
    q: float
    dte: int
    iv_spread_pts: float = float("nan")
    iv_bid: float = float("nan")
    iv_ask: float = float("nan")

    def greeks(self, iv = None) -> dict:
        v = self.iv if iv is None else iv
        g = bs_greeks(self.spot, self.K, self.dte / 365.0, self.r, self.q, v, "C")
        return {k: float(g[k]) for k in ("delta", "gamma", "vega_pt", "theta_day")}


class SyntheticQuotes:
    label = "SYNTHETIC (Black-Scholes at SPY 30d IV, flat term structure; not historical option prices)"

    def __init__(self, mkt, iv_ref, cfg):
        self.mkt, self.iv, self.cfg = mkt, iv_ref, cfg
        self.hs = cfg.syn_half_spread_vol_pts / 100.0

    def candidates(self, date, spot):
        F = float(forward(spot, self.mkt.at[date, "rate"], self.mkt.at[date, "div_yield"], self.cfg.syn_dte / 365.0))
        return (pd.Timestamp(date) + pd.Timedelta(days=self.cfg.syn_dte), float(round(F)), "C"), self.hs

    def get(self, date, key):
        exp, K, _ = key
        iv = self.iv.get(date, np.nan)

        if not np.isfinite(iv):
            return None
        
        row, dte = self.mkt.loc[date], (exp - pd.Timestamp(date)).days
        a = (row["close"], K, max(dte, 0) / 365.0, row["rate"], row["div_yield"])

        return Quote(
            key,
            K,
            exp,
            float(bs_price(*a, max(iv - self.hs, 1e-3), "C")),
            float(bs_price(*a, iv + self.hs, "C")),
            float(bs_price(*a, iv, "C")),
            float(iv),
            float(row["close"]),
            float(row["rate"]),
            float(row["div_yield"]),
            dte, 2 * self.hs * 100,
            max(iv - self.hs, 1e-3), iv + self.hs
        )


class RealQuotes:
    label = "REAL Bloomberg quotes (single expiry 2027-01-15; Greeks by our Black-Scholes at smile IV)"

    def __init__(self, chain, cfg):
        self.cfg = cfg
        calls = chain[chain["cp"] == "C"]
        self.by_date = {d: g for d, g in chain.groupby("date")}
        self.idx = calls.set_index(["date", "expiry", "strike"]).sort_index()

    def candidates(self, date, spot):
        day = self.by_date.get(pd.Timestamp(date))
        if day is None:
            return None
        
        cq, _ = select_call(day, self.cfg.min_dte, self.cfg.max_dte, self.cfg.max_moneyness)
        if cq is None:
            return None
        
        return (cq.expiry, cq.strike, "C"), cq.spread_volpts / 200.0

    def get(self, date, key):
        exp, K, _ = key

        try:
            r = self.idx.loc[(pd.Timestamp(date), exp, K)]
        except KeyError:
            return None
        
        if not (np.isfinite(r["bid"]) and np.isfinite(r["ask"])) or r["ask"] <= 0:
            return None
        
        iv = float(r["iv_smile"]) if np.isfinite(r["iv_smile"]) else np.nan

        return Quote(
            key,
            float(K),
            exp,
            float(r["bid"]),
            float(r["ask"]),
            float(r["mid"]),
            iv,
            float(r["spot"]),
            float(r["rate"]),
            float(r["div_yield"]),
            int(r["dte"]),
            float(r["iv_spread_pts"]),
            float(r["iv_bid"]),
            float(r["iv_ask"])
        )
