# Handoff notes (for another model / future you)

## State
Stage 1 complete: data -> features -> Bayesian walk-forward forecaster -> evaluation -> sweeps. 12 tests pass.
Run `python -m pytest -q` before changing anything; `test_prediction_truncation_invariant` is the leakage guard.

## Conventions that must not break
1. Everything a model sees at row *t* is observable at close of *t*. Targets are forward-looking and NaN for the last `h` rows.
2. Training at forecast index *i* uses only rows `j <= i - horizon` (embargo). Keep this in any new model.
3. Vol quantities are annualized, in **decimals** (0.17 = 17%). Model works in **log annualized variance**.
4. Mean-variance forecast `exp(loc + sd^2/2)` is for QLIKE; median `exp(loc)` is for log-scale errors. `evaluation.py` documents this.
5. Never forward-fill option prices; never present synthetic (Black-Scholes) P&L as historical trading results.

## Interfaces the next stages should use
```python
from src.feature_engineering import build_features      # FeatureSet(X, ctx, y, iv, fwd_vol, spec)
from src.walkforward import walk_forward_bayes, fit_at, explain_latest
from src.bayesian_model import predict_nig, prob_exceed  # prob_exceed(loc, scale, df, log(IV**2)) = P(RV^2 > IV^2)
bp = walk_forward_bayes(fs)   # DataFrame[loc, scale, df, y, iv] indexed by forecast date (out-of-sample)
```
Signal rule to implement next: long vol if `P(RV^2 > (IV+m)^2) > conf`, short if `P(RV^2 < (IV-m)^2) > conf`, where `m` is a
cost margin in vol points. Compare against point-forecast rules (`f > IV*(1+delta)`) from the benchmarks, to show whether
*uncertainty* adds value beyond the point forecast.

## Options layer and planned next stages
Options pricing is implemented in `options/black_scholes.py`; `options/chain.py` builds the enriched chain and selects a single valid call nearest the forward, without requiring a put.

1. `signal_generation.py`: rules above; threshold sensitivity.
2. `backtester.py`: one engine for a **long call + short underlying** gamma scalp, with two quote sources:
   *synthetic* (BS at SPY IV +/- half-spread) over 2017-2026, and *real* (the 8 contracts). Select a valid call
   nearest the forward without requiring a put; hedge with `-call_delta * multiplier` shares and rebalance daily.
   Use non-overlapping trades held `h` days; report P&L attribution (delta/gamma/theta/vega/residual) and costs.
3. `ibkr_paper.py` (ib_async): paper-only guards (port 7497/4002, account prefix DU), human approval, logging, CSV fallback.

## Known limitations / honest findings so far
* Implied vol is a very strong baseline. At the tenor-matched horizon (21d) the Bayes model ties it on log-scale error and
  is slightly worse on QLIKE; its advantage is calibrated uncertainty, not a more accurate point forecast.
* Decay (`half_life`) and short rolling windows hurt out-of-sample; expanding windows were best on both periods.
* Sweep winner on `sel_*` did not hold up on `hold_*`; treat single-context "wins" skeptically.
* Forecasts begin ~late 2018 (SPY IV starts Dec 2016 + 252d drawdown + `min_train=500`).


## Update 2026-12-02 (market-maker stage)
* `trading/mm.py` + `strategy=mm_passive`: passive, delta-neutral vol quoting. Diagnosis and results: `docs/STRATEGY_REPORT.md`.
* Finding: forecast adds no edge over IV (probabilities flat vs outcomes, corr +0.02). `mm_model_weight` must stay 0.
* mm_passive P&L = assumed spread capture; measure real fill/adverse selection via `paper/` logs before believing it.
* `paper/` = IBKR paper runner (dry-run default, guards, mock-tested; IBKRGateway untested against live TWS).
* Engine fixes: kill-switch reset, hard stop, FIFO netting for mm_passive.
