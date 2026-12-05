# trading/ : delta-hedged single-call volatility strategies (simulation only)

Separate from `forecasting/` (the learned model) and `options/` (Black-Scholes, chain, Greeks). No straddles.

The strategy descriptions below initially refer to the daily `run_trading.py`
engine. The intraday `run_intraday.py` strategies use a separate minute-bar
simulation, described in their own section.

* **Long vol** = BUY one call (fill at ask), SHORT `delta*100*n` shares. **Short vol** = SELL the call (fill at bid), BUY the shares.
* Hedge is recomputed daily from `options.black_scholes.bs_greeks` at the smile IV and rebalanced when off by >= `hedge_min_shares`.
* Signal (`signal.py`): `P(RV^2 > (IV+m)^2) >= conf_long` -> long; `P(RV^2 < (IV-m)^2) >= conf_short` -> short.
  `m` = quoted half-spread (vol) + `margin_vol_pts`. This equals "market IV is outside our confidence band", so the band
  (q10..q90 vol, in the signals CSV as `vol_lo/vol_hi`) is also a two-sided vol quote whose width is our uncertainty.
* **Safety skew**: `conf_short (0.85) > conf_long (0.80)`; short vega cap = `max_short_vega_frac` (0.5) x long cap.
* **Position awareness**: `inventory_skew` shifts the confidence bar by net vega / cap (long inventory makes more longs harder, shorts easier);
  sizing = vega budget left on that side x confidence `(P-conf)/(1-conf)`.
* **`market_maker`**: quotes both sides around the forecast median vol. Half-width is
  `max(min_quote_half_spread_vol_pts, uncertainty_multiplier * (vol90 - vol10) / 2)`;
  inventory skews the center to lean back toward flat. A buy is simulated when the observed
  market ask IV is at/below our bid IV; a sell when the market bid IV is at/above our ask IV.
  Fills are booked at our theoretical limit price. This daily-snapshot crossing proxy does not
  model queue position, intraday order paths, or adverse selection and is not proof of passive fills.
  Gross vega is capped by `max_gross_vega` as well as the existing net/side limits.
  Daily close hedging keeps delta approximately neutral; it is not intraday gamma scalping.
* **Calibration**: raw intervals were too wide (80% covered ~91%). `interval_scale='auto'` rescales predictive width using ONLY outcomes known
  at the time (rows j <= i-h). `--set interval_scale=1.0` uses the raw model.
* Costs: option spread (cross bid/ask), $0.65/contract, hedge shares `hedge_cost_bps`. Equity is marked at mid, so costs show up when incurred.
* Per-day P&L attribution in `daily.csv`: `pnl_delta` (option delta + hedge), `pnl_gamma`, `pnl_theta`, `pnl_vega`, `pnl_expiry`, `pnl_resid`, costs. Tested to reconcile to equity change.
  `trades.pnl_est` is an ideal-delta-hedged option estimate and does not allocate actual hedge P&L/costs per trade; use portfolio equity for realized strategy performance.

* **`mm_passive`** (recommended structure; see docs/STRATEGY_REPORT.md): quotes at the market, widened by relative forecast uncertainty,
  ask side extra-wide under stress, center = market mid (model weight 0 by default), inventory skew, FIFO netting of opposite fills,
  delta hedged with shares. Fill model is an ASSUMPTION (`mm_fill_prob`, `mm_adverse_vol_pts`): its P&L is spread capture, not forecast skill.
  Sweeps: `python -m trading.sweep adverse|fill|spread|width|inventory|weight`. Diagnostics: `python -m trading.diagnose`.
* Kill switch: halts new trades for `halt_days` after a `dd_kill` drawdown and re-baselines the peak when the halt ends; `max_total_loss` is a permanent stop.

## Run
```
python main.py forecast --horizon 21                  # once: writes outputs/tables/bayes_forecasts_h21.csv
python run_trading.py --mode synthetic --compare      # directional baselines plus market_maker
python run_trading.py --mode synthetic --compare-widths 0.1 0.25 0.5 1.0
python run_trading.py --mode real --compare-widths 0.1 0.25 0.5 1.0
python run_trading.py --mode synthetic --strategy market_maker --set uncertainty_multiplier=1.0
python run_trading.py --mode real --compare
python run_trading.py --mode synthetic --strategy prob --set conf_long=0.7 --set conf_short=0.8 --set interval_scale=1.0
python -m pytest tests/test_trading_engine.py -q
```
Each `run_trading.py` invocation saves to
`outputs/trading_runs/<YYYYMMDD_HHMMSS_microseconds>/`. Scenario subfolders
use the scenario name and effective date range, and contain `daily.csv`,
`trades.csv`, `signals.csv`, and `summary.json`; the run root contains
`run_details.json`, and `comparison/` contains `comparison.csv`, long-form
`daily_pnl.csv`, and `cumulative_pnl.png`. This matches the intraday run layout.
The daily engine records
completed trades rather than intraday fill events, so it does not produce a
separate `fills.csv`.
`run_trading.py --compare-widths` runs directional strategies once, then both
market makers for each value. It applies the values to `uncertainty_multiplier`
for `market_maker` and `mm_width_gamma` for `mm_passive`; those controls have
different meanings, so compare widths within each strategy. Width-specific
scenario results are saved in separate folders.

## Alpaca minute-bar backtest

The separate `run_intraday.py` workflow uses historical Alpaca SPY and standard-call
minute bars; it does not place live or paper orders. It selects a roughly 45-DTE ATM
call using that session's first regular-hours SPY bar, uses the previous session's
forecast for signals, and schedules fills no earlier than a later minute. Delta
hedges are also scheduled for a later minute.

```bash
python run_intraday.py --start 2025-01-01 --end 2025-06-30 --compare
python run_intraday.py --start 2025-01-01 --end 2025-06-30 --compare-widths 0.1 0.25 0.5 1.0
python run_intraday.py --download-only --start 2025-01-01 --end 2025-06-30
python run_intraday.py --strategy market_maker --set mm_uncertainty_multiplier=1.5
python run_intraday.py --strategy market_maker --compare-exercise-styles
python run_intraday.py --strategy market_maker --exercise-style european
python run_intraday.py --compare-widths 0.1 0.25 0.5 1.0 --compare-exercise-styles
python -m pytest tests/test_alpaca_history.py tests/test_intraday_engine.py -q
```

By default it uses a recent complete six-month cache when available; otherwise
it requests six months through the latest completed weekday. All Alpaca minute
bar requests reject same-day and future end dates. It uses the IEX stock feed
and Alpaca's indicative options feed, and caches CSVs under the ignored
`data/alpaca_intraday/` directory. Add `APCA_API_KEY_ID` and
`APCA_API_SECRET_KEY` to the ignored `.env` file before downloading. Reusing a
valid cache does not make an options-data request. A first download, refresh, or
requested range outside the cache requires Alpaca options-data access, including
a signed OPRA agreement. Use `--refresh-data` to replace the cache. Each
simulation command saves all results under one timestamped folder in
`outputs/intraday_runs/`.

### Intraday simulated-book market making (`market_maker`, `mm_passive`)

* **`prob`** uses the forecast distribution: it buys or sells volatility only
  when the modeled probability clears the corresponding confidence threshold.
  Position sizing grows with confidence. **`point`** instead compares one
  point forecast of fair volatility with market IV, requiring the configured
  `point_delta` edge; it does not use probability thresholds. These are
  directional strategies, not two-sided market makers.
* **`market_maker`** continuously quotes both sides around modeled fair vol,
  with width increasing as forecast uncertainty increases. It can immediately
  trade at the estimated market bid/ask if a newly posted quote is marketable.
  **`mm_passive`** uses the same forecast-centered, uncertainty-scaled quote
  book, but is post-only and will not take liquidity when posting.
* `mm_uncertainty_multiplier` controls the intraday width sensitivity for both
  market makers; `min_quote_half_spread_vol_pts` sets the minimum half-width.
  `--compare-widths` runs `prob`, `point`, `always_short`, and `always_long`
  once each, plus both market makers at every requested multiplier. History is
  loaded/downloaded once per command and reused across those simulations.
* SPY options are American-style. Intraday CLI runs default to American pricing
  with a Cox-Ross-Rubinstein tree; `--exercise-style european` selects
  Black-Scholes instead. `--compare-exercise-styles` runs each planned scenario
  under both styles on the same bars and assumptions, with each style's own
  implied volatility, Greeks, and model-generated quote/mark prices. This can
  be combined with `--compare` or `--compare-widths`. The configured style is
  written to each run's summary and comparison table.

Quotes rest in a simulated order book across minute bars. The event order is
deliberate: already-resting quotes are checked against each new bar before the
engine posts or reprices quotes using that bar. Thus a prior quote that crosses
fills first; a newly submitted marketable quote instead fills immediately at the
estimated data bid/ask. A quote cannot fill from the same bar that created it.

* A later bar trading through a resting limit fills at our limit; if it opens
  through the limit, the fill uses the bar open. Touch-only fills use
  `mm_touch_fill_prob`.
* Each bar's shared fill budget is `max(1, floor(volume * mm_participation))`
  contracts, allocated in order time priority. Unchanged quotes keep their
  priority; significant price or size changes cancel and replace. DAY orders
  are cancelled at session end.
* `mm_passive` is post-only. Both strategies use uncertainty-scaled widths,
  inventory skew, vega limits, and a gamma cap. Opposite fills net FIFO against
  existing inventory before opening new exposure.
* `fills.csv` records fill time, source, age, price, reference, limit, and size;
  the summary reports fills and book activity.
* Options are no longer opened or quoted within `expiry_exit_sessions` (default
  2 trading sessions) of expiration. This stops extending inventory; it does
  not lock positions in place. Existing positions get exit orders, which retry
  if option bars are temporarily unavailable. If option bars are missing,
  positions are marked using the selected pricing model at their last observed
  IV; these are valuation marks only, never fill prices.
  `modeled_option_marks` in `daily.csv` and `summary.json` counts reliance on
  these marks. Any position still open at expiration is
  settled at intrinsic value using the equivalent physical call assignment
  (shares at strike), and the mark-to-settlement adjustment is reported as
  `pnl_expiry`. These modeled marks do not replace missing historical quotes.

The American tree uses the continuous dividend yield available in
`market_daily.csv`; that input is a trailing estimate, not a dated cash-dividend
schedule. The American run therefore values early-exercise rights but does not
reconstruct exact ex-dividend exercise/assignment events. Any position still
open at expiry is settled physically at intrinsic value.

Every simulation command creates
`outputs/intraday_runs/<YYYYMMDD_HHMMSS_microseconds>/`. Each scenario saves
`daily.csv`, `trades.csv`, `signals.csv`, `fills.csv`, and `summary.json` in a
strategy-specific subfolder there. The run root also contains `run_details.json`.
The daily and intraday runners share output helpers in `trading/run_output.py`
for scenario files, comparison CSVs, and the cumulative P&L graph. The
`comparison/` subfolder contains
`comparison.csv`, long-form `daily_pnl.csv`, and `cumulative_pnl.png`. The
comparison includes the
configured starting capital, total return, geometric annualized return, and
annualized Sharpe ratio. Sharpe is computed from daily equity returns with a
zero risk-free rate and the conventional `sqrt(252)` annualization factor;
annualized return is CAGR using 252 trading sessions per year.
Daily results and summaries also report gross marked exposure (absolute option
values plus absolute SPY hedge notional) and long-position value (long options
and long SPY shares only), each in dollars and as a percentage of starting
capital. Maxima and averages are computed across minute bars and summarized
per session in `daily.csv`; these are exposure measures, not broker margin or
cash reserved for short positions.
While simulations run, the terminal shows the current scenario, processed
minute bars, elapsed time, and estimated remaining time for the full comparison.
Scalar American-tree and European pricing results are cached in memory and reused
across scenarios in the same command when their pricing inputs match. The cache
is bounded and is not retained between separate command invocations.

The configured starting capital is the simulation's initial equity, not a
broker margin estimate. Buying power and margin are not modeled, so actual
capital requirements—especially for short calls—cannot be inferred from these
backtests.

This remains an approximation, not a full market simulation or evidence of
trading performance. Alpaca option minute bars are trade OHLC, not historical
bid/ask quotes, so the engine estimates the current bid/ask using
`--option-half-spread-bps`. It cannot model queue position, hidden liquidity,
market impact, or adverse selection beyond the observed bar. Delta hedging and
costs are simulated, and buying power/margin are not modeled. In particular,
short-call results are not a capital-feasibility estimate.

## Two modes (do not mix them up)
* `synthetic`: BS prices at the day's 30d SPY IV +/- `syn_half_spread_vol_pts`, 45-DTE ATM call, 2019-2026. A MODEL; never call it historical option P&L.
  Flat term structure and no skew mean it cannot capture IV moves on the specific option; vega P&L here is just the 30d IV changing.
* `real`: the Bloomberg contracts (one expiry, 2027-01-15, 46-847 DTE). The call nearest the forward within `max_moneyness` is traded,
  so it is far-dated for most of the sample (vega-dominated, low gamma). Signal still compares the 21d forecast with 30d SPY IV: tenor mismatch.

## Paper trading
Paper and live order submission are out of scope for this historical-backtest
workflow. `run_intraday.py` downloads historical data and simulates fills; it
does not connect to a brokerage account or place orders.
