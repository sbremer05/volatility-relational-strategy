"""
Load the Bloomberg Excel exports into clean pandas objects.

Bloomberg "HP"/BDH exports have a 6-line metadata header, then a header row starting with "Date".
Known quirks handled here (found by inspecting the real files):
    - SPY_data.xlsx has a handful of rows whose Date is an Excel serial integer (e.g. 42346)
        instead of a datetime. These are converted, not dropped.
    - Files are sorted newest-first; we sort ascending.
    - VIX / rates contain holiday dates that SPY does not; the master calendar is SPY's.
    - HIST_VOL(10) and IMPLIED_VOL_DAILY (SPY) start ~Dec 2016 (NaN before).
    - Rates are quoted in percent (4.25 == 4.25%); converted to decimals.
    Nothing is forward-filled except rates/VIX onto the SPY calendar (limit 3 days, counted and reported).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import RAW_DIR, PROC_DIR

# Excel's epoch for serial dates
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")

_OPT_RE = re.compile(r"SPY US (\d{2}/\d{2}/\d{2}) ([CP])(\d+(?:\.\d+)?) Equity")

def _to_timestamp(x) -> pd.Timestamp:
    if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
        return _EXCEL_EPOCH + pd.Timedelta(days = int(x))
    
    return pd.Timestamp(x)


def read_bloomberg_xlsx(path: Path) -> Tuple[dict, pd.DataFrame]:
    """
    Return (meta, df).
    
    df is indexed by Data ascending, columns are Bloomberg field names.
    """
    raw = pd.read_excel(path, header = None)

    meta = {"security": str(raw.iloc[0, 1]), "file": Path(path).name}
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Date"]

    if len(hdr) == 0:
        raise ValueError(f"{path}: could not find a 'Date' header row. Open the file and check it.")

    h = hdr[0]

    df = raw.iloc[h + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[h]]

    is_serial = df["Date"].map(lambda v: isinstance(v, (int, float, np.integer, np.floating)))
    meta["n_serial_dates_repaired"] = int(is_serial.sum())

    df["Date"] = df["Date"].map(_to_timestamp)
    df = df.set_index("Date").sort_index()

    meta["n_duplicate_dates"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep = "last")]

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return meta, df


def load_market(raw_dir: Path = RAW_DIR, verbose: bool = False) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Master daily frame on the SPY calendar.
    
    Columns: open, high, low, close, volume, tr_ret (decimal), hv10_bbg (decimal), iv_spy (decimal),
             vix, vix_open/high/low, rate (decimal), div_yield (decimal, trailing-year estimate)
    """
    metas: Dict[str, dict] = {}
    m_spy, spy = read_bloomberg_xlsx(raw_dir / "SPY_data.xlsx")
    m_vix, vix = read_bloomberg_xlsx(raw_dir / "VIX_data.xlsx")
    m_rate, rate = read_bloomberg_xlsx(raw_dir / "rates_data.xlsx")
    metas.update(SPY = m_spy, VIX = m_vix, RATES = m_rate)

    mkt = pd.DataFrame(index = spy.index)
    mkt["open"], mkt["high"], mkt["low"], mkt["close"] = spy["PX_OPEN"], spy["PX_HIGH"], spy["PX_LOW"], spy["PX_LAST"]
    mkt["volume"] = spy["PX_VOLUME"]
    mkt["tr_ret"] = spy["DAY_TO_DAY_TOT_RETURN_GROSS_DVDS"] / 100.0
    mkt["hv10_bbg"] = spy.get("HIST_VOL(10)") / 100.0
    mkt["iv_spy"] = spy.get("IMPLIED_VOL_DAILY") / 100.0

    n_before = len(mkt)
    v = vix.reindex(mkt.index)
    r = rate.reindex(mkt.index)

    metas["VIX"]["n_filled_on_spy_calendar"] = int(v["PX_LAST"].isna().sum())
    metas["RATES"]["n_filled_on_spy_calendar"] = int(r["PX_LAST"].isna().sum())

    mkt["vix"] = v["PX_LAST"].ffill(limit = 3)
    mkt["vix_open"], mkt["vix_high"], mkt["vix_low"] = v["PX_OPEN"].ffill(limit = 3), v["PX_HIGH"].ffill(limit = 3), v["PX_LOW"].ffill(limit = 3)
    mkt["rate"] = r["PX_LAST"].ffill(limit = 3) / 100.0

    metas["SPY"]["n_rows"] = n_before

    # dividend yield estimated from (total return - price return): positive spikes on ex-dividend days
    px_ret = mkt["close"].pct_change()
    div_ret = (mkt["tr_ret"] - px_ret)
    # ignore rounding noise
    div_ret = div_ret.where(div_ret > 0.0007, 0.0)
    dy = div_ret.rolling(252, min_periods=60).sum()
    mkt["div_yield"] = dy.bfill().clip(0.0, 0.05)

    if verbose:
        print(mkt.tail())

    return mkt, metas


def load_option_panel(raw_dir: Path = RAW_DIR, mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Long-format panel of every option contract file in calls/ and puts/.

    NOTE: all supplied contracts share one expiry (2027-01-15) and cover 2024-09-20 onward, so this
    panel is a sample, not a full historical chain. It is NOT used as model training data.
    """
    frames = []
    for sub in ("calls", "puts"):
        for f in sorted((raw_dir / sub).glob("*.xlsx")):
            meta, df = read_bloomberg_xlsx(f)
            mt = _OPT_RE.match(meta["security"])

            if not mt:
                raise ValueError(f"Cannot parse option ticker '{meta['security']}' in {f.name}")
            
            exp = pd.to_datetime(mt.group(1), format = "%m/%d/%y")
            out = pd.DataFrame(index = df.index)

            out["ticker"] = meta["security"]
            out["expiry"] = exp
            out["cp"] = mt.group(2)
            out["strike"] = float(mt.group(3))
            out["open"], out["high"], out["low"], out["last"] = df.get("PX_OPEN"), df.get("PX_HIGH"), df.get("PX_LOW"), df.get("PX_LAST")
            out["volume"], out["bid"], out["ask"] = df.get("PX_VOLUME"), df.get("PX_BID"), df.get("PX_ASK")
            out["open_int"] = df.get("OPEN_INT")
            out["iv_bbg"] = df.get("IVOL_MID") / 100.0

            frames.append(out.reset_index().rename(columns = {"index": "date", "Date": "date"}))

    panel = pd.concat(frames, ignore_index = True)
    panel["mid"] = (panel["bid"] + panel["ask"]) / 2.0
    panel["spread_pct"] = (panel["ask"] - panel["bid"]) / panel["mid"]
    panel["dte"] = (panel["expiry"] - panel["date"]).dt.days

    if mkt is not None:
        panel = panel.merge(
            mkt[["close", "rate", "div_yield"]].rename(columns = {"close": "spot"}),
            left_on = "date",
            right_index = True,
            how = "left"
        )
        
    return panel.sort_values(["date", "cp", "strike"]).reset_index(drop = True)


def build_processed(raw_dir: Path = RAW_DIR, out_dir: Path = PROC_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents = True, exist_ok = True)
    mkt, _ = load_market(raw_dir)
    panel = load_option_panel(raw_dir, mkt)

    mkt.to_csv(out_dir / "market_daily.csv", index_label = "date")
    panel.to_csv(out_dir / "options_panel.csv", index = False)

    return mkt, panel


def load_processed(proc_dir: Path = PROC_DIR) -> pd.DataFrame:
    """
    Fast reload of market_daily.csv (written by build_processed).
    """
    return pd.read_csv(proc_dir / "market_daily.csv", index_col="date", parse_dates = True)