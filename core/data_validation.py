"""
Data validation report.

Run via `python main.py validate`.

Writes outputs/tables/data_validation.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TABLE_DIR, TRADING_DAYS
from core.data_loader import load_market, load_option_panel


def validate(write: bool = True) -> str:
    mkt, metas = load_market()
    panel = load_option_panel(mkt=mkt)
    L = ["# Data validation report", ""]

    L += [
        "## Underlying / macro series",
        "",
        "| series | rows | first | last | max gap (days) | dup dates | serial dates repaired | filled on SPY calendar |",
        "|---|---|---|---|---|---|---|---|"
    ]

    spy_idx = mkt.index

    L.append(
        f"| SPY | {len(mkt)} | {spy_idx.min().date()} | {spy_idx.max().date()} | "
        f"{int(spy_idx.to_series().diff().dt.days.max())} | {metas['SPY']['n_duplicate_dates']} | "
        f"{metas['SPY']['n_serial_dates_repaired']} | - |"
    )
    
    for k in ("VIX", "RATES"):
        m = metas[k]
        L.append(f"| {k} | (on SPY cal.) | - | - | - | {m['n_duplicate_dates']} | {m['n_serial_dates_repaired']} | {m['n_filled_on_spy_calendar']} |")

    L += [
        "",
        "## Missing values in the master frame",
        "",
        "| column | NaN count | first valid |",
        "|---|---|---|"
    ]

    for c in mkt.columns:
        fv = mkt[c].first_valid_index()
        L.append(f"| {c} | {int(mkt[c].isna().sum())} | {fv.date() if fv is not None else '-'} |")

    r = np.log(mkt["close"]).diff()

    L += [
        "",
        "## Sanity checks",
        "",
        f"- Largest |daily log return|: {r.abs().max():.4f} on {r.abs().idxmax().date()}",
      f"- Non-positive prices: {int((mkt['close'] <= 0).sum())}",
      f"- high < low violations: {int((mkt['high'] < mkt['low']).sum())}",
        f"- close outside [low, high]: {int(((mkt['close'] > mkt['high'] + 1e-6) | (mkt['close'] < mkt['low'] - 1e-6)).sum())}",
      f"- VIX range: {mkt['vix'].min():.2f} to {mkt['vix'].max():.2f}",
      f"- SPY IV range: {mkt['iv_spy'].min():.3f} to {mkt['iv_spy'].max():.3f}",
        f"- Rate range (decimal): {mkt['rate'].min():.4f} to {mkt['rate'].max():.4f}",
      f"- Estimated SPY dividend yield, last obs: {mkt['div_yield'].iloc[-1]:.4f}",
      f"- corr(SPY IV, VIX) on overlap: {mkt['iv_spy'].corr(mkt['vix'] / 100):.3f}"
    ]

    own = r.rolling(10).std() * np.sqrt(TRADING_DAYS)

    L.append(
        f"- Our 10d realized vol vs Bloomberg HIST_VOL(10): mean abs diff {float((own - mkt['hv10_bbg']).abs().mean()):.4f} "
        f"(Bloomberg uses a different estimator/annualization; we use our own RV everywhere)"
    )

    L += [
        "",
        "## Option panel (sample only, NOT used for model training)",
        "",
        f"- Contracts: {panel['ticker'].nunique()}  | rows: {len(panel)}",
        f"- Expiries: {sorted(panel['expiry'].dt.date.unique().tolist())}",
        f"- Date range: {panel['date'].min().date()} to {panel['date'].max().date()}",
        f"- DTE range: {int(panel['dte'].min())} to {int(panel['dte'].max())} days",
        f"- Crossed quotes (bid>ask): {int((panel['bid'] > panel['ask']).sum())}",
        f"- Zero/negative bids: {int((panel['bid'] <= 0).sum())}",
        f"- Median bid-ask spread (% of mid): {panel['spread_pct'].median():.3%}",
        "",
        "| ticker | rows | bid/ask present | IV present | last present | open int present |",
        "|---|---|---|---|---|---|"
    ]

    for t, g in panel.groupby("ticker"):
        L.append(
            f"| {t} | {len(g)} | {int(g['bid'].notna().sum())} | {int(g['iv_bbg'].notna().sum())} | "
            f"{int(g['last'].notna().sum())} | {int(g['open_int'].notna().sum())} |"
        )

    txt = "\n".join(L) + "\n"

    if write:
        TABLE_DIR.mkdir(parents = True, exist_ok = True)
        (TABLE_DIR / "data_validation.md").write_text(txt)

    return txt
