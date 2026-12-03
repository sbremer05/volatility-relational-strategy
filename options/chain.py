"""
Turn raw option quotes into a Black-Scholes-enriched chain, and select a tradable call
for a long-call, delta-hedged gamma scalp.

build_chain(panel) -> one row per (date, contract) with:
    T, fwd, ln_k_fwd           time to expiry (years, calendar/365), forward, ln(K / F)
    iv_mid / iv_bid / iv_ask   OUR Black-Scholes implied vol from mid / bid / ask
    iv_smile                   IV used for Greeks: OTM-side leg of the strike (see black_scholes.py)
    delta, gamma, vega_pt, theta_day, bs_mid   Greeks and theoretical value at iv_smile (per share)
    iv_spread_pts              (iv_ask - iv_bid) * 100  : the quote width in VOL POINTS (vega-normalized spread)
    bbg_diff_pts               (iv_mid - Bloomberg IVOL_MID) * 100 : model validation
    quote_ok                   bid > 0, ask >= bid, and spread/mid <= max_leg_spread_pct

select_call(day) selects one valid call nearest the forward; it does not require a put.
CallQuote.hedge_shares() gives the short underlying shares needed to delta hedge the long call position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from options.black_scholes import bs_greeks, forward, implied_vol
from options.config import OptionsConfig


def build_chain(panel: pd.DataFrame, cfg: OptionsConfig = OptionsConfig()) -> pd.DataFrame:
    c = panel.copy()
    c["T"] = c["dte"] / 365.0
    c["fwd"] = forward(c["spot"], c["rate"], c["div_yield"], c["T"])
    c["ln_k_fwd"] = np.log(c["strike"] / c["fwd"])
    c["quote_ok"] = ((c["bid"] > 0) & (c["ask"] >= c["bid"]) & ((c["ask"] - c["bid"]) / c["mid"] <= cfg.max_leg_spread_pct))

    for col in ("mid", "bid", "ask"):
        c[f"iv_{col}"] = implied_vol(c[col], c["spot"], c["strike"], c["T"], c["rate"], c["div_yield"], c["cp"],
                                     lo = cfg.iv_lo, hi = cfg.iv_hi)
    c["iv_spread_pts"] = (c["iv_ask"] - c["iv_bid"]) * 100.0
    c["bbg_diff_pts"] = (c["iv_mid"] - c["iv_bbg"]) * 100.0

    # smile IV: OTM-side leg per (date, expiry, strike); falls back to the other leg if needed
    c["is_otm"] = ((c["cp"] == "C") & (c["ln_k_fwd"] >= 0)) | ((c["cp"] == "P") & (c["ln_k_fwd"] < 0))
    key = ["date", "expiry", "strike"]
    otm_iv = c[c["is_otm"] & c["iv_mid"].notna()].set_index(key)["iv_mid"]
    any_iv = c[c["iv_mid"].notna()].groupby(key)["iv_mid"].mean()
    idx = pd.MultiIndex.from_frame(c[key])
    smile = pd.Series(otm_iv.reindex(idx).to_numpy(), index = c.index)
    fallback = pd.Series(any_iv.reindex(idx).to_numpy(), index = c.index)
    c["iv_smile"] = smile.where(smile.notna(), fallback) if cfg.smile_prefer_otm else c["iv_mid"]
    c["smile_from_otm"] = smile.notna()

    g = bs_greeks(c["spot"].to_numpy(), c["strike"].to_numpy(), c["T"].to_numpy(), c["rate"].to_numpy(),
                  c["div_yield"].to_numpy(), c["iv_smile"].to_numpy(), c["cp"].to_numpy())
    for name in ("delta", "gamma", "vega_pt", "theta_day"):
        c[name] = g[name]
    c["bs_mid"] = g["price"]
    return c.sort_values(["date", "expiry", "strike", "cp"]).reset_index(drop = True)


@dataclass
class CallQuote:
    date: pd.Timestamp
    expiry: pd.Timestamp
    strike: float
    dte: int
    spot: float
    rate: float
    div_yield: float
    T: float
    ln_k_fwd: float
    bid: float                  # per share
    ask: float
    mid: float
    iv_bid: float
    iv_ask: float
    iv_mid: float
    delta: float                # per call share, at the smile IV
    gamma: float
    vega_pt: float
    theta_day: float
    iv_smile: float
    multiplier: int

    @property
    def spread_volpts(self) -> float:
        return (self.iv_ask - self.iv_bid) * 100.0

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid

    def key(self) -> tuple:
        return (pd.Timestamp(self.expiry).strftime("%Y-%m-%d"), float(self.strike), "C")

    def hedge_shares(self, contracts: int = 1) -> float:
        """Short shares to delta-hedge this many long call contracts at the current delta."""
        return -self.delta * self.multiplier * contracts


def select_call(
    day: pd.DataFrame,
    min_dte: int = 0,
    max_dte: Optional[int] = None,
    max_moneyness: float = 0.03,
    cfg: OptionsConfig = OptionsConfig(),
) -> tuple[Optional[CallQuote], str]:
    """
    Return (CallQuote | None, reason). `day` is the chain for ONE date.
    Picks the valid call with the smallest |ln(K/F)|; no put leg is required.
    """
    if day.empty:
        return None, "no_chain"
    d = day[(day["cp"] == "C") & day["quote_ok"] & day["iv_smile"].notna() & (day["dte"] >= min_dte)]
    if max_dte is not None:
        d = d[d["dte"] <= max_dte]
    if d.empty:
        return None, "no_usable_calls_in_dte_window"
    best = d.assign(abs_m = d["ln_k_fwd"].abs()).sort_values(["abs_m", "dte"]).iloc[0]
    if best["abs_m"] > max_moneyness:
        return None, f"not_atm(|ln K/F|={best['abs_m']:.3f}>{max_moneyness})"

    return CallQuote(
        date = pd.Timestamp(best["date"]), expiry = pd.Timestamp(best["expiry"]), strike = float(best["strike"]),
        dte = int(best["dte"]), spot = float(best["spot"]), rate = float(best["rate"]),
        div_yield = float(best["div_yield"]), T = float(best["T"]), ln_k_fwd = float(best["ln_k_fwd"]),
        bid = float(best["bid"]), ask = float(best["ask"]), mid = float(best["mid"]),
        iv_bid = float(best["iv_bid"]), iv_ask = float(best["iv_ask"]), iv_mid = float(best["iv_mid"]),
        delta = float(best["delta"]), gamma = float(best["gamma"]), vega_pt = float(best["vega_pt"]),
        theta_day = float(best["theta_day"]), iv_smile = float(best["iv_smile"]), multiplier = cfg.multiplier,
    ), "ok"
