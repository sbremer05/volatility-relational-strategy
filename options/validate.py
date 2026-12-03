"""
Validation of the Black-Scholes layer against Bloomberg's IVOL_MID and put-call parity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bbg_comparison(chain: pd.DataFrame) -> pd.DataFrame:
    """
    Our BS IV (from mid) minus Bloomberg IV, in vol points, by option type and moneyness bucket.
    """
    d = chain.dropna(subset = ["iv_mid", "iv_bbg"]).copy()
    d["moneyness"] = pd.cut(
        d["ln_k_fwd"],
        [-9, -0.10, -0.03, 0.03, 0.10, 9],
        labels = ["K<<F (<-10%)", "-10..-3%", "ATM (+/-3%)", "3..10%", "K>>F (>10%)"]
    )

    g = d.groupby(["cp", "moneyness"], observed = True)["bbg_diff_pts"]
    out = g.agg(
        n = "count",
        mean = "mean",
        median = "median",
        p05 = lambda x: x.quantile(.05),
        p95 = lambda x: x.quantile(.95)
    )

    return out.round(3)


def parity_check(chain: pd.DataFrame) -> pd.DataFrame:
    """
    C - P vs S e^{-qT} - K e^{-rT}.
    
    Gaps reflect quote noise + American early-exercise value in the put.
    """
    d = chain[chain["quote_ok"]].pivot_table(index = ["date", "expiry", "strike"], columns = "cp", values = "mid").dropna()
    meta = chain.drop_duplicates(["date", "expiry", "strike"]).set_index(["date", "expiry", "strike"])
    d = d.join(meta[["spot", "rate", "div_yield", "T", "ln_k_fwd"]])
    d["parity_gap"] = (d["C"] - d["P"]) - (d["spot"] * np.exp(-d["div_yield"] * d["T"]) - d.index.get_level_values("strike") * np.exp(-d["rate"] * d["T"]))
    
    return d.reset_index()
