# trading/ : delta-hedged single-call volatility strategies (simulation only)

Separate from `forecasting/` (the learned model) and `options/` (Black-Scholes, chain, Greeks). No straddles.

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
* Per-day P&L attribution in `daily.csv`: `pnl_delta` (option delta + hedge), `pnl_gamma`, `pnl_theta`, `pnl_vega`, `pnl_resid`, costs. Tested to reconcile to equity change.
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
python run_trading.py --mode synthetic --strategy market_maker --set uncertainty_multiplier=1.0
python run_trading.py --mode real --compare
python run_trading.py --mode synthetic --strategy prob --set conf_long=0.7 --set conf_short=0.8 --set interval_scale=1.0
python -m pytest tests/test_trading_engine.py -q
```
Outputs: `outputs/trading_runs/<mode>_<strategy>/{daily,trades,signals}.csv, summary.json`.

## Two modes (do not mix them up)
* `synthetic`: BS prices at the day's 30d SPY IV +/- `syn_half_spread_vol_pts`, 45-DTE ATM call, 2019-2026. A MODEL; never call it historical option P&L.
  Flat term structure and no skew mean it cannot capture IV moves on the specific option; vega P&L here is just the 30d IV changing.
* `real`: the Bloomberg contracts (one expiry, 2027-01-15, 46-847 DTE). The call nearest the forward within `max_moneyness` is traded,
  so it is far-dated for most of the sample (vega-dominated, low gamma). Signal still compares the 21d forecast with 30d SPY IV: tenor mismatch.

## Not built
IBKR paper trading (`broker.py` has a stub). Plan: paper-only ports 7497/4002, account prefix DU, human approval, logging, CSV fallback.
