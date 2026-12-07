# Development handoff

## Current project state

The repository includes Bloomberg daily-data processing, a Bayesian
walk-forward realized-volatility forecaster, option-pricing utilities, a daily
options backtester, and an Alpaca minute-bar backtester. The trading workflows
are historical simulations only; the `IBKRBroker` in `trading/broker.py` is a
stub, and no command submits paper or live orders.

Start with the root [README](../README.md) for the project map and limitations.
The [forecasting guide](../forecasting/README.md) documents the NIG model,
target, and evaluation. The [trading guide](../trading/README.md) documents
both simulation engines and their execution assumptions.

## Typical workflow

```bash
python -m pip install -r requirements.txt
python main.py build-data
python main.py validate
python main.py forecast --horizon 21
python run_trading.py --mode synthetic --compare-widths 0.1 0.25 0.5 1.0
python run_intraday.py --compare-widths 0.1 0.25 0.5 1.0
python -m pytest -q
```

`build-data` expects Bloomberg workbooks under `data/raw/`. A forecast run saves
its detailed results under `outputs/runs/` and publishes
`outputs/tables/bayes_forecasts_h{horizon}.csv` for the daily and intraday
trading runners. A sweep does not publish a selected trial automatically.
Intraday history is cached under `data/alpaca_intraday/`; first downloads or
refreshes require Alpaca credentials and appropriate options-data access.

Each trading invocation creates a timestamped run directory containing
scenario results, `run_details.json`, and comparison artifacts. Do not remove
or overwrite another run when investigating results; use the recorded
configuration, dates, and cached input files to reproduce it.

## Invariants to preserve

1. The target at date `t` uses returns after `t`; it must not enter the
   information set at `t`.
2. At forecast index `i`, training must exclude unfinished forward targets:
   only rows `j <= i - horizon` are eligible. Preserve this embargo in
   training, calibration, and model selection.
3. Volatility values are annualized decimals; the learning target is log
   annualized realized variance.
4. Do not forward-fill option prices. Model-based marks for missing intraday
   bars are valuation-only and must never be treated as fills.
5. Keep synthetic Black-Scholes results labeled as modeled prices, not
   historical option performance.
6. Minute-bar simulated fills, utilization metrics, and configured starting
   capital are not broker execution, margin, or buying-power estimates.
7. Forecasts predict realized volatility, not implied volatility. Any use of
   forecast volatility as option fair IV must be treated as an assumption,
   with tenor mismatch and variance risk premium considered.

## Reproducibility and interpretation

The current data manifest records request settings and coverage but does not
guarantee a content-addressed snapshot of every downloaded bar. The Alpaca
cache can be refreshed in place; therefore equal start/end dates alone do not
prove that two runs used identical data. Preserve or hash input files when
reproducibility across code or data revisions is required.

For P&L comparisons, first verify scenario configuration, exercise style,
effective date range, and actual input bars. Daily and intraday engines have
different fill and timing assumptions, so their outputs are not expected to
match exactly. The intraday book is closer to an order-lifecycle simulation,
but it still infers fills from trade bars and lacks queue, NBBO, market impact,
and broker buying-power data.

Run focused tests for the changed component, then the full suite when
appropriate. The regression test
`test_prediction_truncation_invariant` guards forecast leakage. No code change
should be considered validated based only on documentation or a CLI starting
successfully; exercise the relevant test or run path.
