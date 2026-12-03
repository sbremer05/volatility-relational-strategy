# volatility-relational-strategy
Quantitative research into context-dependent implied vs. realized volatility relationships, probabilistic forecasting, and systematic options trading strategies. Includes Bayesian modeling, volatility regime analysis, delta-hedged backtesting, and paper trading.


# Probabilistic Volatility Forecasting (Stage 1: the learning model)

Learns, from Bloomberg history, how much SPY will realize over the next *h* trading days **given today's
market context**, and returns a full predictive *distribution* (not just a number). That distribution is what
later stages (signals, a long-call delta-hedged gamma scalp, IBKR paper trading) will consume, via
`P(realized variance > implied variance)`.

**Status:** data pipeline + forecasting model + evaluation + context sweeps are done and tested.
**Not built yet (by design):** backtester, signals, IBKR paper trading. See `docs/HANDOFF.md`.

## Quick start
```bash
pip install -r requirements.txt
python main.py build-data                  # Bloomberg .xlsx -> data/processed/*.csv
python main.py validate                    # outputs/tables/data_validation.md
python main.py forecast --horizon 21       # Bayes vs benchmarks, tables + plots
python main.py explain  --horizon 21       # what the model believes as of the last data date
python main.py sweep --grid configs/sweep_example.yaml
python -m pytest -q                        # 12 tests incl. no-look-ahead checks
python playground.py                       # scratchpad: edit and run
```
Tweak any context from the CLI: `python main.py forecast --horizon 10 --set train_window=504 --set half_life=126 --set "rv_windows=[5,21,63]"`

## What the model is
* **Target** `y_t = log( 252/h * sum_{i=1..h} r_{t+i}^2 )` : log annualized realized *variance* over the next *h* days.
* **Features** (all known at close of day *t*): log realized variance over several lookbacks, log VIX, IV-minus-RV
  spread, VIX changes, trailing returns, |return|, drawdown, vol-of-vol, Parkinson high-low vol, downside variance.
* **Model**: Bayesian linear regression, Normal-Inverse-Gamma prior, closed form (`src/bayesian_model.py`).
  Output per day: a Student-t predictive distribution `(loc, scale, df)` over `y`.
* **Overlap discount**: consecutive *h*-day targets overlap, so *n* rows carry ~*n/h* independent observations.
  `likelihood_power='auto'` = 1/h tempers the likelihood so intervals are not overconfident.
* **Walk-forward**: the forecast at day *i* trains only on rows whose target finished by *i* (`j <= i - h`).
  Test `test_prediction_truncation_invariant` proves a forecast is unchanged if all later data is deleted.

## The two kinds of "context window" (all fields of `ContextSpec` in `config.py`)
| What | Fields | Meaning |
|---|---|---|
| **Forward length** | `horizon` | days of future realized vol to predict (5, 10, 21, 63...) |
| **Lookback context** | `rv_windows`, `return_windows`, `vix_change_windows`, `drawdown_window`, `vol_of_vol_window`, `range_vol_window`, `downside_window` | how far back each feature looks |
| **Training memory** | `train_window` (rolling N obs, `None`=expanding), `half_life` (exp. decay) | how much history the model learns from |
| **Context-aware learning** | `similarity_bandwidth` + `similarity_features`, `regime='vix_terciles'` | weight past days that *resemble today* (kernel), or train mostly on same-VIX-regime days |
| **Shrinkage** | `prior_precision`, `likelihood_power`, `a0`, `b0` | how strongly to regularize |
| **Which IV** | `iv_source` = `SPY_IV` (Bloomberg ATM IV) or `VIX` | what the model is compared against / spread feature |

Safeguard: if weights concentrate on fewer than `min_effective_obs` (150) effective observations, they are
blended toward uniform (prevents degenerate fits from tiny kernels / short half-lives).

## Loss metrics (does it need one? yes, for *evaluation and choosing contexts*)
The Bayesian fit itself has no tunable training loss (closed form; it is the exact posterior). A loss is needed to
*score forecasts out-of-sample* and decide which context is best. Implemented in `src/evaluation.py`:
* **QLIKE** (primary; on variance): `a/p - log(a/p) - 1`. Standard for volatility; punishes under-prediction more.
* **rmse_vol / mae_vol**, **rmse_logvar**, **bias_logvar**.
* **nlpd** (negative log predictive density; proper score for the *whole distribution*), **cov50/80/90/95**
  (interval coverage; should match nominal), **pit_ks** (calibration).
* **Skill vs implied** `1 - qlike/qlike_implied`: comparable across horizons.
* **Diebold-Mariano test with Newey-West variance** (`dm_test`) because *h*-day targets overlap.
Benchmarks: `implied` (IV^2), `hist_rv`, `ewma`, `har` (OLS), `garch` (GARCH(1,1)-t).

## Sweeps without fooling yourself
`run_sweep` scores every context on the same dates, in two periods: **sel_*** (test_start -> holdout_start) to
*choose*, **hold_*** (afterwards) to *confirm once*. In the shipped example the best context on `sel_*`
(`train_window=504`) was among the worst on `hold_*`: that is the failure this split exists to expose.
Do not keep re-tuning against `hold_*`.

## Data caveats (details: `docs/DATA_NOTES.md`)
* Only SPY/VIX/rates (+ SPY ATM IV from Dec 2016) have long history; the model trains on those.
* The 8 option files are a **single expiry (Jan-15-2027), Sep-2024 -> Nov-2026**, i.e. 46-847 DTE. They are loaded
  (`options_panel.csv`) but are **not** model inputs and cannot support a 30-45 DTE backtest by themselves.
* `SPY_IV`/VIX are ~30-calendar-day implied vols. Only `horizon=21` is tenor-matched to them; beating IV at
  h=5 or h=63 is partly a tenor mismatch, not skill.

## Layout
```
config.py              ContextSpec + paths            main.py          CLI
src/data_loader.py     xlsx -> clean frames           src/feature_engineering.py   features + target
src/data_validation.py report                         src/bayesian_model.py        NIG regression
src/walkforward.py     walk-forward + weighting       src/volatility_models.py     benchmarks
src/evaluation.py      losses, DM, regimes            src/context_sweep.py         grid sweeps
src/experiment.py      one-spec runner                src/visualization.py         plots
configs/sweep_example.yaml   tests/   playground.py   docs/HANDOFF.md  docs/DATA_NOTES.md
```
