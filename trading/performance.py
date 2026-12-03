from __future__ import annotations
import numpy as np
import pandas as pd


def summarize(daily: pd.DataFrame, trades: pd.DataFrame, capital: float) -> dict:
    if daily.empty:
        return {"days": 0, "n_trades": 0}

    eq = daily["equity"].astype(float)
    previous_equity = eq.shift(1)
    previous_equity.iloc[0] = capital
    ret = eq.div(previous_equity).sub(1.0)
    sd = ret.std()
    ending_equity = float(eq.iloc[-1])
    total_return = ending_equity / capital - 1.0
    cagr = (
        (ending_equity / capital) ** (252.0 / len(eq)) - 1.0
        if ending_equity > 0 and capital > 0
        else float("nan")
    )
    equity_with_start = pd.concat(
        [pd.Series([capital], dtype=float), eq.reset_index(drop=True)],
        ignore_index=True,
    )
    drawdown = equity_with_start.div(equity_with_start.cummax()).sub(1.0).iloc[1:]
    out = {
        "days": len(eq),
        "total_pnl": float(ending_equity - capital),
        "total_return": float(total_return),
        "ann_return": float(cagr),
        "ann_return_arithmetic": float(ret.mean() * 252),
        "ann_vol": float(sd * np.sqrt(252)),
        "sharpe": float(ret.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
        "max_drawdown": float(drawdown.min()),
        "n_trades": int(len(trades)),
        "costs_total": float(daily[["cost_spread", "cost_fees", "cost_hedge"]].sum().sum()),
    }

    for c in ("pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_resid"):
        out[c] = float(daily[c].sum())

    if len(trades):
        p = trades["pnl_est"]
        out.update(
            win_rate = float((p > 0).mean()),
            avg_trade = float(p.mean()),
            profit_factor = float(p[p > 0].sum() / -p[p < 0].sum()) if (p < 0).any() else float("inf"),
            n_long = int((trades["side"] > 0).sum()),
            n_short = int((trades["side"] < 0).sum())
        )
        
    return out
