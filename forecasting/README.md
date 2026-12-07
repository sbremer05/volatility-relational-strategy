# Forecasting

This package builds a walk-forward predictive distribution for SPY's future
realized volatility. The forecast is a distribution over **realized variance**,
not a direct forecast of an option's implied volatility.

## Target and features

For horizon \(h\) trading days, the target at day \(t\) is

```text
y_t = log((252 / h) * sum(r[t+1 : t+h+1] ** 2))
```

It is log annualized forward realized variance, computed from SPY total-return
daily returns. The last `h` targets are unavailable because their forward
returns have not yet occurred.

Features use information observable at the forecast date: trailing realized
variance, returns, VIX level and changes, SPY implied volatility and
IV-minus-RV context when configured, drawdown, volatility of volatility,
Parkinson range volatility, downside semivariance, and absolute return.
Feature selection and windows are configured by `ContextSpec` in
[`spec.py`](spec.py).

## Bayesian model

[`bayesian_model.py`](bayesian_model.py) fits Bayesian linear regression with a
Normal-Inverse-Gamma prior in closed form; it does not use MCMC. The model
standardizes features using only the training sample and returns a Student-t
predictive distribution `(loc, scale, df)` for `y`.

Adjacent forward targets overlap: two consecutive 21-day targets share most
of their returns. `likelihood_power="auto"` tempers the likelihood by
approximately `1 / horizon` to avoid treating every overlapping row as
independent information. Training weights can also reflect recency,
similarity to the current market context, or VIX regime. A minimum effective
sample-size safeguard blends overly concentrated weights toward uniform
weights.

Because `y` is log variance:

* `exp(loc / 2)` is the predictive median volatility.
* The predictive variance forecast used for QLIKE is based on the predictive
  mean of `exp(y)` (with a finite-variance approximation for the Student-t).
* Probability signals compare the predictive distribution with thresholds
  derived from implied volatility. This does not make the forecast itself an
  implied-volatility forecast.

## Walk-forward and evaluation

At forecast index `i`, training excludes outcomes that have not completed:
only target rows `j <= i - horizon` may be used. Keep this embargo in any
training, calibration, or feature-selection change. The
`test_prediction_truncation_invariant` test protects against future-data
leakage.

Forecast evaluation includes QLIKE on variance, volatility/log-variance error,
negative log predictive density, interval coverage, probability integral
transform diagnostics, and comparisons with implied-volatility and
historical/statistical benchmarks. VIX-regime summaries and Diebold-Mariano
tests are available for additional analysis. See
[`evaluation.py`](evaluation.py) and [`experiment.py`](experiment.py).

The horizon should be aligned with the implied-volatility benchmark's tenor
before interpreting relative performance. In particular, SPY ATM IV and VIX
are approximately 30-calendar-day measures; comparing them to a substantially
shorter or longer realized-volatility horizon introduces a tenor mismatch.

## Commands

```bash
python main.py build-data
python main.py validate
python main.py forecast --horizon 21
python main.py explain --horizon 21
python main.py forecast --horizon 10 --set train_window=504 --set half_life=126
python main.py sweep --grid config/sweep_example.yaml --name context_sweep
```

`--set` accepts `ContextSpec` fields as Python literals, for example:

```bash
python main.py forecast --horizon 21 --set "rv_windows=[5,21,63]"
```

Forecast runs save their spec, metrics, regime table, forecast tables, and
figures under `outputs/runs/`. A single-context forecast also exports
`outputs/tables/bayes_forecasts_h{horizon}.csv` for the trading runners.
A sweep writes each trial and a summary under its own timestamped run folder.
Choose a configuration using the selection period and treat the holdout as a
one-time confirmation; repeated tuning against the holdout makes it no longer
an independent check.

## Inputs and known constraints

`main.py build-data` reads Bloomberg workbooks from `data/raw/` and produces
`data/processed/market_daily.csv` and `options_panel.csv`. See
[`../docs/DATA_NOTES.md`](../docs/DATA_NOTES.md) for the inspected data,
conversions, and coverage.

The option panel is not used to train the realized-volatility model. The
available option files contain a limited group of strikes sharing one expiry;
they are useful for pricing and chain checks but are not a full historical
rolling option chain. Other constraints include:

* The model's RV target and market IV inputs can differ in horizon and include
  a variance risk premium.
* Long-window features and the minimum training sample delay the first
  out-of-sample forecasts.
* Context sweeps can overfit their selection period; preserve the holdout for
  confirmation rather than repeated selection.

See the root [README](../README.md) for project-wide limits and the
[trading guide](../trading/README.md) for how forecasts are used by the
simulators.
