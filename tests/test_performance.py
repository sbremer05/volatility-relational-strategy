import numpy as np
import pandas as pd
import pytest

from trading.performance import summarize


def test_summary_uses_daily_equity_returns_and_reports_annualized_sharpe_and_cagr():
    capital = 100_000.0
    daily_returns = np.array([0.01, -0.005] * 126)
    equity = capital * np.cumprod(1.0 + daily_returns)
    daily = pd.DataFrame(
        {
            "equity": equity,
            "cost_spread": 0.0,
            "cost_fees": 0.0,
            "cost_hedge": 0.0,
            "pnl_delta": 0.0,
            "pnl_gamma": 0.0,
            "pnl_theta": 0.0,
            "pnl_vega": 0.0,
            "pnl_resid": 0.0,
        },
        index=pd.date_range("2025-01-01", periods=len(equity), freq="B"),
    )

    summary = summarize(daily, pd.DataFrame(columns=["pnl_est"]), capital)
    expected_sharpe = daily_returns.mean() / daily_returns.std(ddof=1) * np.sqrt(252)

    assert summary["total_return"] == pytest.approx(equity[-1] / capital - 1.0)
    assert summary["ann_return"] == pytest.approx(summary["total_return"])
    assert summary["sharpe"] == pytest.approx(expected_sharpe)

