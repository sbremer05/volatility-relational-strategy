# Volatility Relational Strategy

Research code for forecasting SPY realized volatility from market context and
testing options strategies against historical and synthetic data. The project
contains a Bayesian forecasting pipeline, option-pricing utilities, a daily
options backtester, and an Alpaca minute-bar backtester.

The simulation commands do **not** submit paper or live orders. Backtest
performance is historical evidence for the selected data period and assumptions,
not a promise of future performance.

## Project areas

| Area | Purpose | Guide |
|---|---|---|
| `core/`, `data/` | Bloomberg workbook ingestion and processed market data | [Data notes](docs/DATA_NOTES.md) |
| `forecasting/` | Forward realized-volatility features, Bayesian NIG model, walk-forward forecasts, evaluation, and context sweeps | [Forecasting guide](forecasting/README.md) |
| `options/` | European and American call pricing, Greeks, implied volatility, and option-chain selection | Source modules under `options/` |
| `trading/` | Signals, sizing, hedging, daily and minute-bar simulation, and run outputs | [Trading guide](trading/README.md) |
| `docs/HANDOFF.md` | Current workflow, invariants, and development handoff | Handoff |

## Quick start

Use Python with the dependencies in `requirements.txt`. The input Bloomberg
workbooks should be under `data/raw/`; generated data and outputs are ignored by
Git.

```bash
python -m pip install -r requirements.txt
python main.py build-data
python main.py validate
python main.py forecast --horizon 21
python run_trading.py --mode synthetic --compare-widths 0.1 0.25 0.5 1.0
python run_intraday.py --compare-widths 0.1 0.25 0.5 1.0
python -m pytest -q
```

`main.py forecast` creates a timestamped forecast run under `outputs/runs/` and
also writes `outputs/tables/bayes_forecasts_h{horizon}.csv`, which the trading
runners consume. Context sweeps use
`python main.py sweep --grid config/sweep_example.yaml`; they compare model
contexts and do not automatically publish a selected trial as the trading
forecast.

Intraday runs default to a six-month period ending at the latest completed
weekday. Alpaca history may require API credentials and options-data permission
for an initial download or refresh. See the [trading guide](trading/README.md)
before running a download or interpreting a simulation.

## End-to-end workflow

1. Prepare and validate daily Bloomberg data.
2. Generate out-of-sample forecasts and evaluate them against benchmarks.
3. Use a chosen forecast file as input to the daily or intraday strategy
   simulator.
4. Inspect each timestamped run's configuration, scenario outputs, and
   comparison artifacts. Do not select a model or strategy solely from an
   in-sample or repeatedly consulted holdout result.

## Important limitations

* Forecasts target **future realized volatility**, not option implied
  volatility. Using an RV forecast as an option's fair IV is a modeling
  assumption; variance risk premium and forecast/option tenor mismatch can
  matter.
* Synthetic option prices are generated with Black-Scholes and a flat
  volatility term structure. They are not historical option prices.
* The supplied Bloomberg option history contains a limited set of strikes for
  one expiry, not a complete rolling option chain. It cannot alone support a
  realistic rolling 30–45 DTE historical options backtest.
* Intraday option inputs are minute trade bars, not historical bid/ask quotes.
  Simulated fills do not reproduce queue priority, hidden liquidity, market
  impact, or actual broker execution.
* Starting capital and reported exposure/utilization are simulation
  measurements, not a broker buying-power or margin calculation. Short-call
  capital requirements cannot be inferred from these reports.
* The American option model uses a continuous dividend-yield estimate rather
  than dated cash dividends and does not reconstruct exact early-exercise
  assignment events.

For model assumptions and evaluation details, see the
[forecasting guide](forecasting/README.md). For strategy mechanics, execution
assumptions, data requirements, and output layouts, see the
[trading guide](trading/README.md).
