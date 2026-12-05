"""
CLI for the forecasting stage.

python main.py build-data                       # parse Bloomberg xlsx -> data/processed/*.csv
python main.py validate                         # data validation report
python main.py forecast --horizon 21            # one context: Bayes vs benchmarks, tables + plots
python main.py forecast --horizon 10 --set train_window=504 --set half_life=126
python main.py sweep --grid config/sweep_example.yaml
python main.py explain --horizon 21             # latest posterior coefficients + today's predictive dist.

Any ContextSpec field can be overridden with  --set field= alue  (python literal; lists as [5,10,21]).
"""

from __future__ import annotations
from scipy import stats

import argparse
import ast
import sys

import numpy as np
import pandas as pd
import yaml

from config import PROC_DIR, TABLE_DIR
from forecasting import ContextSpec, context_sweep, visualization as viz
from core import data_loader
from forecasting.bayesian_model import prob_exceed
from core.data_validation import validate
from forecasting.experiment import run_suite
from forecasting.feature_engineering import build_features
from forecasting.run_output import create_run_dir, utc_now, write_run_details
from forecasting.walkforward import explain_latest

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def _market() -> pd.DataFrame:
    f = PROC_DIR / "market_daily.csv"
    if not f.exists():
        print("data/processed/market_daily.csv missing -> building from data/raw ...")
        return data_loader.build_processed()[0]

    return data_loader.load_processed()


def _export_trading_forecast(
    forecasts: pd.DataFrame,
    horizon: int,
    output_dir=TABLE_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_path = output_dir / f"bayes_forecasts_h{horizon}.csv"
    forecasts.to_csv(forecast_path, index_label="date")
    return forecast_path


def _spec_from_args(a) -> ContextSpec:
    kw = {}

    for item in a.set or []:
        k, v = item.split("=", 1)
        v = ast.literal_eval(v) if v not in ("None", "null") else None

        if k in context_sweep._TUPLE_FIELDS and isinstance(v, list):
            v = tuple(v)

        kw[k] = v

    if a.horizon:
        kw["horizon"] = a.horizon
    if a.iv_source:
        kw["iv_source"] = a.iv_source

    return ContextSpec().with_(**kw)

def cmd_forecast(a):
    mkt = _market()
    spec = _spec_from_args(a)
    benchmarks = None if a.no_benchmarks else ("hist_rv", "ewma", "implied", "har", "garch")
    run_dir = create_run_dir(a.tag or f"forecast_h{spec.horizon}")
    started_at = utc_now()
    details = {
        "status": "started",
        "started_at": started_at,
        "command": "forecast",
        "spec": spec.to_dict(),
        "benchmarks": list(benchmarks) if benchmarks else [],
    }
    write_run_details(run_dir, details)
    print(f"Context: {spec}\n")

    res = run_suite(mkt, spec, benchmarks = benchmarks)
    trading_forecast_path = _export_trading_forecast(res.bayes, spec.horizon)
    res.metrics.to_csv(run_dir / "metrics.csv")
    res.regimes.to_csv(run_dir / "regimes.csv")
    res.bayes.to_csv(run_dir / "bayes_forecasts.csv", index_label = "date")
    res.benchmarks.to_csv(run_dir / "benchmark_forecasts.csv", index_label = "date")

    print("== Model comparison (common out-of-sample dates; lower loss = better) ==")
    print(res.metrics.sort_values("qlike"))
    print("\n== By VIX regime ==")
    print(res.regimes)

    figures_dir = run_dir / "figures"
    viz.forecast_vs_actual(res.bayes, output_dir = figures_dir)
    viz.calibration(res.bayes, output_dir = figures_dir)
    details.update({
        "status": "completed",
        "completed_at": utc_now(),
        "forecast_count": len(res.bayes),
        "scored_forecast_count": int(res.bayes["y"].notna().sum()),
        "forecast_dates": {
            "start": res.bayes.index.min().isoformat() if len(res.bayes) else None,
            "end": res.bayes.index.max().isoformat() if len(res.bayes) else None,
        },
        "outputs": [
            "metrics.csv",
            "regimes.csv",
            "bayes_forecasts.csv",
            "benchmark_forecasts.csv",
            "figures/forecast_vs_actual.png",
            "figures/calibration.png",
        ],
        "trading_forecast_export": str(trading_forecast_path),
    })
    write_run_details(run_dir, details)
    print(f"\nSaved this forecast run to {run_dir}")
    print(f"Trading forecast saved to {trading_forecast_path}")


def cmd_sweep(a):
    mkt = _market()
    with open(a.grid, encoding = "utf-8") as f:
        cfg = yaml.safe_load(f)
    base = ContextSpec().with_(**{k: (tuple(v) if k in context_sweep._TUPLE_FIELDS and isinstance(v, list) else v)
                                 for k, v in (cfg.get("base") or {}).items()})
    specs = context_sweep.expand_grid(base, cfg["grid"])
    print(f"{len(specs)} contexts to evaluate")

    run_dir = create_run_dir(a.name)
    started_at = utc_now()
    details = {
        "status": "started",
        "started_at": started_at,
        "command": "sweep",
        "grid_file": str(a.grid),
        "base_spec": base.to_dict(),
        "grid": cfg["grid"],
        "holdout_start": cfg.get("holdout_start", "2024-01-01"),
        "trial_count": len(specs),
    }
    write_run_details(run_dir, details)
    df = context_sweep.run_sweep(
        mkt,
        specs,
        holdout_start = details["holdout_start"],
        output_dir = run_dir
    )
    out = context_sweep.save_sweep(df, "sweep_summary", output_dir = run_dir)

    cols = [c for c in (
        "name",
        "sel_qlike",
        "sel_nlpd",
        "sel_rmse_vol",
        "sel_cov80",
        "sel_qlike_skill_vs_implied",
        "hold_qlike",
        "hold_cov80",
        "hold_qlike_skill_vs_implied"
    ) if c in df.columns]

    print(df[cols].to_string(index = False))
    details.update({
        "status": "completed",
        "completed_at": utc_now(),
        "summary_file": out.name,
    })
    write_run_details(run_dir, details)
    print(f"\nSaved sweep and trial outputs to {run_dir}. Choose a context on sel_*; confirm once on hold_*.")


def cmd_explain(a):
    mkt = _market()
    spec = _spec_from_args(a)
    fs = build_features(mkt, spec)
    ex = explain_latest(fs)
    p = ex["pred"]
    iv = float(fs.iv.iloc[-1])

    print(f"As of {ex['date'].date()}  horizon={spec.horizon}d  iv_source={spec.iv_source} (IV={iv:.1%})")
    print(f"Predictive median forward vol : {np.exp(p['loc'] / 2):.1%}")

    for lv, z in ((0.5, 0.6745), (0.9, 1.645)):
        q = stats.t.ppf(0.5 + lv / 2, p["df"]) * p["scale"]
        print(f"  {int(lv * 100)}% interval: {np.exp((p['loc'] - q) / 2):.1%} - {np.exp((p['loc'] + q) / 2):.1%}")

    print(f"P(realized var > implied var) = {float(prob_exceed(p['loc'], p['scale'], p['df'], np.log(iv ** 2))):.1%}")
    print("\nPosterior coefficients (standardized features; mean +/- sd):")

    for n, m, s in ex["coefs"]:
        print(f"  {n:16s} {m:+.4f} +/- {s:.4f}")


def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    sub.add_parser("validate")

    for name in ("forecast", "explain"):
        p = sub.add_parser(name)
        p.add_argument("--horizon", type = int)
        p.add_argument("--iv-source", choices = ["SPY_IV", "VIX"])
        p.add_argument("--set", action = "append", help = "ContextSpec override, e.g. --set train_window=504")

        if name == "forecast":
            p.add_argument("--tag", default = "")
            p.add_argument("--no-benchmarks", action = "store_true")

    p = sub.add_parser("sweep")
    p.add_argument("--grid", required = True)
    p.add_argument("--name", default = "sweep")

    a = ap.parse_args()

    if a.cmd == "build-data":
        m, o = data_loader.build_processed()
        print(f"market_daily.csv {m.shape}, options_panel.csv {o.shape} written to {PROC_DIR}")
    elif a.cmd == "validate":
        print(validate())
    elif a.cmd == "forecast":
        cmd_forecast(a)
    elif a.cmd == "sweep":
        cmd_sweep(a)
    elif a.cmd == "explain":
        cmd_explain(a)


if __name__ == "__main__":
    sys.exit(main())