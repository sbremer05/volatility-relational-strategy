# volatility-relational-strategy
Quantitative research into context-dependent implied vs. realized volatility relationships, probabilistic forecasting, and systematic options trading strategies. Includes Bayesian modeling, volatility regime analysis, delta-hedged backtesting, and paper trading.

Forecast and sweep commands save each run under `outputs/runs/` in a unique timestamped folder. Forecast runs include model metrics, regime results, Bayesian and benchmark forecasts, plots, and `run_details.json`. Sweep runs include an aggregate `sweep_summary.csv` plus a separate `trial_NNN_*` folder for every context, containing its forecasts, metrics, and run details.
