# Data notes (from inspecting the actual files)

| File | Rows | Range | Notes |
|---|---|---|---|
| SPY_data.xlsx | 2765 | 2015-12-01 -> 2026-11-30 | **6 rows have Excel-serial integer dates** (e.g. 42346); converted by `_to_timestamp`. Fields: OHLC, volume, official close, total-return index, daily total return (**percent**), `HIST_VOL(10)` and `IMPLIED_VOL_DAILY` (percent; NaN before 2016-12-01). |
| VIX_data.xlsx | 2799 | same | 34 holiday dates SPY lacks; dropped by reindexing onto SPY calendar. Total-return columns are meaningless for an index; ignored. |
| rates_data.xlsx | 2870 | same | USGG3M yield in **percent** -> divided by 100. Slightly negative in 2021. |
| calls/*, puts/* | 8 x 550 | 2024-09-20 -> 2026-11-30 | Strikes 730/735/740/745, **all expire 2027-01-15**. Fields: OHLC, volume, bid, ask, open interest, `IVOL_MID` (percent). Put IV missing on ~20% of days (bid/ask always present). No crossed quotes. Median spread 3.3% of mid; wide early on (far-dated, thin). |

Parsing: 6-line header, row 7 is `Date,...`, data newest-first -> sorted ascending. Option ticker regex:
`SPY US MM/DD/YY [CP]strike Equity`.

Derived: `div_yield` = trailing-252d sum of (total return - price return) on ex-div days (~1.07% at the end).
Our own realized vol is used everywhere (Bloomberg `HIST_VOL(10)` differs by ~1 vol pt on average; different estimator).

## What the option files can and cannot do
* Can: sanity-check Black-Scholes pricing/Greeks, estimate real spreads, test hedging mechanics on one expiry.
* Cannot: backtest a rolling 30-45 DTE strategy (contracts are >=46 DTE and mostly LEAPS-like early on: 847 DTE at start,
  so P&L would be vega-dominated, not gamma-dominated). A genuine backtest needs more expiries (OptionMetrics/WRDS, or
  pulling expired monthly contracts via BDH one expiry at a time) or must be labeled a *synthetic* Black-Scholes simulation.

## Dates in this dataset
The data runs to 2026-11-30 and was supplied as-is; nothing here was fetched externally.
