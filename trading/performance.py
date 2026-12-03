from __future__ import annotations
import numpy as np
import pandas as pd


def summarize(daily: pd.DataFrame, trades: pd.DataFrame, capital: float) -> dict:
    if daily.empty:
        return {"days": 0, "n_trades": 0}
    
    eq = daily["equity"]
    ret = eq.diff().fillna(0.0) / capital
    sd = ret.std()
    out = {
        "days": len(eq), "total_pnl": float(eq.iloc[-1] - capital), "total_return": float((eq.iloc[-1] - capital) / capital),
        "ann_return": float(ret.mean() * 252), "ann_vol": float(sd * np.sqrt(252)),
        "sharpe": float(ret.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
        "max_drawdown": float(((eq - eq.cummax()) / capital).min()), "n_trades": int(len(trades)),
         "costs_total": float(daily[["cost_spread", "cost_fees", "cost_hedge"]].sum().sum())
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
