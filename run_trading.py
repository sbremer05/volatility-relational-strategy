"""
python run_trading.py --mode synthetic --compare       # prob vs point vs market_maker vs always_short/long
python run_trading.py --mode synthetic --strategy market_maker  # uncertainty-scaled two-sided vol quotes
python run_trading.py --mode real --strategy prob --set max_net_vega=2000
Forecasts: outputs/tables/bayes_forecasts_h{H}.csv (made by `python main.py forecast --horizon H`).
"""

import argparse, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from trading.config import TradingConfig
from trading.engine import Engine
from trading.quotes import RealQuotes, SyntheticQuotes
from options.chain import build_chain

OUT = ROOT / "outputs"


def load_inputs(horizon):
    f = OUT / "tables" / f"bayes_forecasts_h{horizon}.csv"
    if not f.exists():
        sys.exit(f"Missing {f}. Run: python main.py forecast --horizon {horizon}")
    bp = pd.read_csv(f, index_col=0, parse_dates=True)
    mkt = pd.read_csv(ROOT / "data" / "processed" / "market_daily.csv", index_col=0, parse_dates=True)
    return bp, mkt


def load_chain():
    return build_chain(pd.read_csv(ROOT / "data" / "processed" / "options_panel.csv", parse_dates=["date", "expiry"]))


def build_engine(cfg, bp, mkt, chain=None):
    if cfg.mode == "synthetic":
        return Engine(cfg, bp, mkt, SyntheticQuotes(mkt, bp["iv"], cfg))
    
    return Engine(cfg.with_(start=cfg.start or "2024-09-20"), bp, mkt, RealQuotes(chain if chain is not None else load_chain(), cfg))


def coerce(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass

    return {"None": None, "true": True, "false": False}.get(v, v)


def save(res, name):
    o = OUT / "trading_runs" / name
    o.mkdir(parents=True, exist_ok=True)
    res.daily.to_csv(o / "daily.csv"); res.trades.to_csv(o / "trades.csv", index=False); res.signals.to_csv(o / "signals.csv", index=False)
    (o / "summary.json").write_text(json.dumps({"label": res.label, "config": res.cfg.to_dict(), "summary": res.summary}, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="synthetic"); ap.add_argument("--strategy", default="prob")
    ap.add_argument("--horizon", type=int, default=21); ap.add_argument("--compare", action="store_true")
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    kw = {k: coerce(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = TradingConfig(mode=a.mode, strategy=a.strategy, horizon=a.horizon, start=a.start, end=a.end, **kw)
    bp, mkt = load_inputs(cfg.horizon)
    chain = load_chain() if cfg.mode == "real" else None
    rows = []

    for s in (["prob", "point", "market_maker", "mm_passive", "always_short", "always_long"] if a.compare else [cfg.strategy]):
        res = build_engine(cfg.with_(strategy=s, name=f"{cfg.mode}_{s}"), bp, mkt, chain).run()
        save(res, f"{cfg.mode}_{s}")
        rows.append({"strategy": s, **{k: res.summary.get(k) for k in ("total_pnl", "sharpe", "max_drawdown", "n_trades", "n_long", "n_short", "win_rate", "costs_total", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_resid")}})
        
    print(f"[{res.label}]")
    print(pd.DataFrame(rows).set_index("strategy").round(3).to_string())


if __name__ == "__main__":
    main()
