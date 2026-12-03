"""
Context-based IV trends. Needs NO forecasting model: only option quotes and prices.

Two sources, because the supplied option sample is a single expiry (see docs/DATA_NOTES.md):
  1. Long history  : Bloomberg IMPLIED_VOL_DAILY (constant-maturity SPY ATM IV, 2016+) and VIX.
  2. Chain-derived : our own Black-Scholes IV from the option quotes (smile slope, put-call gap,
                     quote width in vol points, ATM IV when the forward sits inside the strike range).

iv_trend_features() is point-in-time (rolling windows only look backward).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TRADING_DAYS


def iv_trend_features(iv: pd.Series, mkt: pd.DataFrame, prefix: str = "iv", pct_window: int = 252) -> pd.DataFrame:
    """
    Level, momentum, z-score, percentile and IV-RV spread for one IV series (decimal vol).
    """
    r = np.log(mkt["close"]).diff()
    rv21 = np.sqrt(TRADING_DAYS * (r ** 2).rolling(21).mean())

    out = pd.DataFrame(index = iv.index)
    out[f"{prefix}"] = iv
    out[f"{prefix}_chg5"] = iv.diff(5)
    out[f"{prefix}_chg21"] = iv.diff(21)

    mu, sd = iv.rolling(pct_window, min_periods = 60).mean(), iv.rolling(pct_window, min_periods = 60).std()
    out[f"{prefix}_z"] = (iv - mu) / sd
    out[f"{prefix}_pctile"] = iv.rolling(pct_window, min_periods = 60).apply(lambda w: float((w[:-1] < w[-1]).mean()), raw = True)
    out[f"{prefix}_minus_rv21"] = iv - rv21.reindex(iv.index)

    return out


def chain_daily_context(chain: pd.DataFrame) -> pd.DataFrame:
    """
    One row per date from the BS-enriched chain: smile slope, put-call IV gap, quote width, ATM IV.
    """
    rows = []
    for date, g in chain.groupby("date"):
        s = g[g["iv_smile"].notna()].drop_duplicates(["expiry", "strike"])
        row = {"date": date}

        if len(s) >= 3:
            s_near = s[s["expiry"] == s["expiry"].min()]
            if len(s_near) >= 3:
                slope = np.polyfit(s_near["ln_k_fwd"], s_near["iv_smile"], 1)[0]
                # d IV / d ln(K/F)
                row["skew_slope"] = float(slope)
                lo, hi = s_near["ln_k_fwd"].min(), s_near["ln_k_fwd"].max()

                # forward inside the strike range
                if lo <= 0 <= hi:
                    row["atm_iv_chain"] = float(np.interp(0.0, s_near["ln_k_fwd"], s_near["iv_smile"]))

        both = g.pivot_table(index = "strike", columns = "cp", values = "iv_mid")
        
        if {"C", "P"} <= set(both.columns):
            near = g.loc[g["ln_k_fwd"].abs().idxmin(), "strike"] if g["ln_k_fwd"].notna().any() else np.nan
            
            if near in both.index and pd.notna(both.loc[near, "C"]) and pd.notna(both.loc[near, "P"]):
                row["put_call_iv_gap_pts"] = float((both.loc[near, "P"] - both.loc[near, "C"]) * 100)

        ok = g[g["quote_ok"] & g["iv_spread_pts"].notna()]
        
        if len(ok):
            row["median_iv_spread_pts"] = float(ok["iv_spread_pts"].median())

        row["min_abs_moneyness"] = float(g["ln_k_fwd"].abs().min())
        rows.append(row)

    return pd.DataFrame(rows).set_index("date")


def build_iv_context(mkt: pd.DataFrame, chain: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Daily context table on the SPY calendar. Chain columns are NaN where there are no option quotes.
    """
    ctx = iv_trend_features(mkt["iv_spy"], mkt, prefix = "spy_iv")
    ctx = ctx.join(iv_trend_features(mkt["vix"] / 100.0, mkt, prefix = "vix")[["vix", "vix_chg5", "vix_z", "vix_pctile"]])
    ctx["vix_minus_spy_iv"] = ctx["vix"] - ctx["spy_iv"]

    if chain is not None and len(chain):
        ctx = ctx.join(chain_daily_context(chain))
        ctx["chain_vs_spy_iv_pts"] = (ctx["atm_iv_chain"] - ctx["spy_iv"]) * 100.0
        
    return ctx
