"""
Parameter sweeps with a selection / holdout split (so a result is not just the best of many tries).
Usage (from project root):  python -m trading.sweep adverse   |  width  |  inventory  |  spread  |  fill
Each run is scored on SELECTION (start .. 2023-12-31) and HOLDOUT (2024-01-01 ..). Choose on selection, confirm holdout once.
`pnl_ex_spread` removes the assumed spread capture (cost_spread < 0 means we earned it) so you can see what is left.
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_trading import build_engine, load_inputs  # noqa: E402
from trading.config import TradingConfig  # noqa: E402

SPLIT = pd.Timestamp("2024-01-01")
GRIDS = {
    "adverse": [(f"adv={a}", dict(mm_adverse_vol_pts=a)) for a in (0.0, 0.25, 0.5, 0.75, 1.0)],
    "fill": [(f"fill={f}", dict(mm_fill_prob=f)) for f in (0.1, 0.2, 0.35, 0.6)],
    "width": [(f"gamma={g}", dict(mm_width_gamma=g)) for g in (0.0, 0.5, 1.0, 2.0)] + [(f"ask_mult={a}", dict(mm_ask_mult=a)) for a in (1.0, 1.5, 2.5)],
    "inventory": [(f"inv_skew={k}", dict(mm_inventory_skew=k)) for k in (0.0, 0.5, 1.0, 2.0)],
    "spread": [(f"syn_hs={h}", dict(syn_half_spread_vol_pts=h)) for h in (0.15, 0.25, 0.5, 1.0)],
    "pull": [(f"pull_u={u}", dict(mm_pull_u=u)) for u in (1e9, 2.5, 1.8, 1.4, 1.2)],
    "weight": [(f"w={w}", dict(mm_model_weight=w)) for w in (0.0, 0.25, 0.5, 1.0)],
}


def score(d: pd.DataFrame, cap: float) -> dict:
    eq, r = d["equity"], d["equity"].diff().fillna(0) / cap
    return dict(pnl=float(d["day_pnl"].sum()), sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
                pnl_ex_spread=float(d["day_pnl"].sum() + d["cost_spread"].sum()), mdd=float(((eq - eq.cummax()) / cap).min()),
                avg_net_vega=float(d["net_vega"].mean()), avg_gross_vega=float(d["gross_vega"].mean()))


def _run(args):
    label, kw, base = args
    bp, mkt = load_inputs(21)
    cfg = TradingConfig(**{**base, **kw})
    res = build_engine(cfg, bp, mkt).run()
    d = res.daily
    out = {"label": label}
    for nm, part in (("sel", d[d.index < SPLIT]), ("hold", d[d.index >= SPLIT])):
        out.update({f"{nm}_{k}": v for k, v in score(part, cfg.capital).items()})
    out["trades"] = res.summary.get("n_trades", 0)
    return out


def main():
    name = sys.argv[1]
    base = dict(mode="synthetic", strategy="mm_passive", start="2019-01-02")
    for kv in sys.argv[2:]:
        k, v = kv.split("=")
        base[k] = float(v) if v.replace(".", "", 1).isdigit() else v
    with Pool(4) as p:
        rows = p.map(_run, [(l, kw, base) for l, kw in GRIDS[name]])
    df = pd.DataFrame(rows).set_index("label")
    show = ["sel_pnl", "sel_sharpe", "sel_pnl_ex_spread", "hold_pnl", "hold_sharpe", "hold_pnl_ex_spread", "sel_avg_net_vega", "trades"]
    print(df[show].round(2).to_string())
    out = ROOT / "outputs" / "tables"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"sweep_mm_{name}.csv")


if __name__ == "__main__":
    main()
