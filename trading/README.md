# Trading simulations

This package consumes out-of-sample forecasts and simulates single-call,
delta-hedged volatility strategies. It contains two different engines:

* `run_trading.py`: daily snapshots, using synthetic Black-Scholes quotes or
  the supplied Bloomberg option history.
* `run_intraday.py`: minute-bar simulation using Alpaca SPY and option trade
  bars.

Neither command connects to a broker or places paper/live orders. Do not treat
simulated fills, capital utilization, or returns as broker execution, margin,
or buying-power estimates.

## Strategies

Both runners support `prob`, `point`, `market_maker`, `mm_passive`,
`always_short`, and `always_long`.

* **`prob`** uses the forecast distribution to estimate
  `P(RV^2 > (IV + m)^2)` and `P(RV^2 < (IV - m)^2)`. It enters when configured
  confidence thresholds are met; size depends on confidence and available
  vega limits.
* **`point`** compares the forecast point estimate with market IV, subject to
  the configured `point_delta` edge.
* **`always_short` / `always_long`** are directional baselines.
* **`market_maker`** quotes both sides around forecast-derived fair volatility.
  Inventory skews the quote center back toward flat.
* **`mm_passive`** differs by engine. In the daily engine it uses the legacy
  market-IV-centered `mm_quote` rule, adjusted by forecast uncertainty and
  inventory; `mm_model_weight` controls how far the forecast can move its
  center and defaults to zero. In the intraday engine it shares the
  forecast-centered simulated-book quote with `market_maker`, but is post-only
  and does not take liquidity when posting.

The model forecasts **future realized volatility**, not option implied
volatility. Treating forecast volatility as fair IV is an assumption; tenor
mismatch and the variance risk premium can affect the edge. For model details,
see the [forecasting guide](../forecasting/README.md).

## Daily backtest

The daily engine processes a daily close, marks options at mid, simulates
option execution costs and re-hedges SPY shares at the close. It is not an
intraday gamma-scalping simulator. P&L attribution is recorded in `daily.csv`;
completed positions are in `trades.csv`. Use portfolio equity for strategy
performance: per-trade `pnl_est` is an ideal-delta-hedged option estimate and
does not allocate actual hedge P&L and costs to each trade.

```bash
python main.py forecast --horizon 21
python run_trading.py --mode synthetic --compare
python run_trading.py --mode synthetic --compare-widths 0.1 0.25 0.5 1.0
python run_trading.py --mode real --compare-widths 0.1 0.25 0.5 1.0
python run_trading.py --mode synthetic --strategy prob --set conf_long=0.7 --set conf_short=0.8
python -m pytest tests/test_trading_engine.py tests/test_run_trading.py -q
```

`--compare-widths` runs directional baselines once, then both market makers
for every requested value. In the daily engine, values map to
`uncertainty_multiplier` for `market_maker` and `mm_width_gamma` for
`mm_passive`; these controls have different meanings, so compare widths within
each strategy.

* `synthetic` generates Black-Scholes prices using SPY's daily implied
  volatility, a flat term structure, and a configured spread. These are
  modeled prices, **not historical option P&L**.
* `real` uses the supplied Bloomberg option quotes. The files cover a limited
  set of strikes for one expiry (2027-01-15), so this is not a rolling
  30–45-DTE option backtest. The traded contract can be far-dated, and the
  signal's realized-volatility horizon may not match the option tenor.

Each invocation creates one timestamped directory under
`outputs/trading_runs/`. Scenario folders contain `daily.csv`, `trades.csv`,
`signals.csv`, and `summary.json`. The run root has `run_details.json`; its
`comparison/` folder contains the scenario comparison, long-form daily P&L,
and cumulative-P&L plot. The daily engine records completed trades rather
than intraday fill events, so it has no separate `fills.csv`.

## Intraday Alpaca backtest

The intraday engine uses historical SPY and standard-call minute bars, selects
a roughly 45-DTE call, uses daily forecasts for signals, and schedules orders
so they cannot fill on the bar that generated them. SPY options are American;
American pricing is the default, with a European-pricing comparison available.

```bash
python run_intraday.py --compare-widths 0.1 0.25 0.5 1.0
python run_intraday.py --start 2025-01-01 --end 2025-06-30 --compare
python run_intraday.py --download-only --start 2025-01-01 --end 2025-06-30
python run_intraday.py --strategy market_maker --compare-exercise-styles
python run_intraday.py --compare-widths 0.1 0.25 0.5 1.0 --compare-exercise-styles
python -m pytest tests/test_alpaca_history.py tests/test_intraday_engine.py tests/test_sim_book.py -q
```

Without explicit dates, the runner uses a recent complete six-month cache if
available; otherwise it requests six months through the latest completed
weekday. The default stock feed is IEX. Data is cached in
`data/alpaca_intraday/`; a valid matching cache avoids a new download. A first
download, refresh (`--refresh-data`), or uncovered date range needs Alpaca
credentials and access to options data, including any required OPRA agreement.
`--download-only` fetches or validates history without running strategies.

Each run is saved under one timestamped folder in `outputs/intraday_runs/`.
Scenario folders contain `daily.csv`, `trades.csv`, `signals.csv`, `fills.csv`,
and `summary.json`; the run root contains `run_details.json` and a
`comparison/` folder with comparison tables and a cumulative-P&L plot.

### Intraday execution assumptions

The simulated book in [`sim_book.py`](sim_book.py) models persistent DAY
orders, but fills are inferred from trade OHLC bars rather than historical
quotes or queue data:

* A resting order is eligible only against a later bar. Trading through the
  limit fills at the limit; an opening gap through it fills at the bar open.
  A touch-only fill uses `mm_touch_fill_prob`.
* Fills are partially limited by `floor(bar volume * mm_participation)` with
  at least one contract of capacity, shared among eligible orders in time
  priority. Significant repricing loses priority; DAY orders are cancelled
  at session end.
* A newly posted marketable `market_maker` quote can fill immediately at an
  estimated data bid/ask. `mm_passive` is post-only. Opposite market-making
  fills net against existing inventory FIFO.
* The estimated option bid/ask is derived from the last trade and
  `--option-half-spread-bps`. Missing option bars may result in model-based
  valuation marks at the last observed IV; these marks are not fill prices.
* Near-expiry entries/quotes are stopped according to `expiry_exit_sessions`.
  Positions remaining at expiration are settled at intrinsic value using
  physical call assignment assumptions.

The American pricing tree uses a continuous dividend-yield estimate, not a
dated cash-dividend schedule. The simulator does not model queue position,
hidden liquidity, market impact, or broker buying power/margin. Its fill and
short-call capital assumptions therefore remain approximate.

The run summary reports gross marked exposure and long-position value in
dollars and as percentages of configured starting capital, including maximum
and average utilization. These are exposure metrics, **not** funds reserved,
maintenance margin, or capital required to carry a short option.

## Interpreting results

Six months of minute bars is a historical backtest over that sample, but
execution remains modeled. More historical periods improve regime coverage;
historical quote and order-book data would be needed to model spreads, queue
priority, and fills more directly. Compare runs only after checking their
configuration, dates, input data, and output manifests. A matching date range
alone does not guarantee identical underlying cached bars.
