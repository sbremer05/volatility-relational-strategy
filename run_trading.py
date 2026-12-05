"""
python run_trading.py --mode synthetic --compare       # prob vs point vs market_maker vs always_short/long
python run_trading.py --mode synthetic --strategy market_maker  # uncertainty-scaled two-sided vol quotes
python run_trading.py --mode real --strategy prob --set max_net_vega=2000
Forecasts: outputs/tables/bayes_forecasts_h{H}.csv (made by `python main.py forecast --horizon H`).
"""

import argparse, math, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from trading.config import TradingConfig
from trading.engine import Engine
from trading.quotes import RealQuotes, SyntheticQuotes
from options.chain import build_chain
from trading.run_output import (
    create_run_dir,
    scenario_output_dir,
    save_scenario_outputs,
    utc_now,
    write_comparison_outputs,
    write_run_details,
)

OUT = ROOT / "outputs"
STRATEGIES = (
    "prob",
    "point",
    "market_maker",
    "mm_passive",
    "always_short",
    "always_long",
)
MARKET_MAKERS = ("market_maker", "mm_passive")
WIDTH_PARAMETERS = {
    "market_maker": "uncertainty_multiplier",
    "mm_passive": "mm_width_gamma",
}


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


def _format_width(value):
    return format(value, ".12g").replace("-", "m").replace(".", "p")


def _scenario_plan(compare, strategy, compare_widths):
    if compare_widths is not None:
        scenarios = [
            (name, None, name)
            for name in STRATEGIES
            if name not in MARKET_MAKERS
        ]
        scenarios.extend(
            (name, width, f"{name}_width_{_format_width(width)}")
            for width in compare_widths
            for name in MARKET_MAKERS
        )
        return scenarios
    names = STRATEGIES if compare else (strategy,)
    return [(name, None, name) for name in names]


def _width_override(strategy, width):
    return {} if width is None else {WIDTH_PARAMETERS[strategy]: width}


def save(res, output_dir):
    return save_scenario_outputs(
        output_dir,
        config=res.cfg.to_dict(),
        summary=res.summary,
        daily=res.daily,
        trades=res.trades,
        signals=res.signals,
        metadata={"label": res.label},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="synthetic"); ap.add_argument("--strategy", default="prob")
    ap.add_argument("--horizon", type=int, default=21); ap.add_argument("--compare", action="store_true")
    ap.add_argument(
        "--compare-widths",
        type=float,
        nargs="+",
        metavar="MULTIPLIER",
        help="Run baselines once and both market makers at each requested width.",
    )
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    if a.compare_widths is not None and (
        any(not math.isfinite(width) or width < 0 for width in a.compare_widths)
        or len(set(a.compare_widths)) != len(a.compare_widths)
    ):
        ap.error("--compare-widths values must be unique, finite, and non-negative")
    kw = {k: coerce(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = TradingConfig(mode=a.mode, strategy=a.strategy, horizon=a.horizon, start=a.start, end=a.end, **kw)
    bp, mkt = load_inputs(cfg.horizon)
    chain = load_chain() if cfg.mode == "real" else None
    rows = []

    scenarios = _scenario_plan(a.compare, cfg.strategy, a.compare_widths)
    run_dir = create_run_dir(OUT / "trading_runs")
    run_details = {
        "status": "started",
        "started_at": utc_now(),
        "command": "run_trading",
        "mode": cfg.mode,
        "config": cfg.to_dict(),
        "scenarios": [label for _, _, label in scenarios],
        "compare_widths": a.compare_widths,
    }
    write_run_details(run_dir, run_details)
    daily_curves = []
    for strategy, width, label in scenarios:
        overrides = {**kw, **_width_override(strategy, width)}
        scenario_cfg = TradingConfig(
            mode=cfg.mode,
            strategy=strategy,
            horizon=cfg.horizon,
            start=cfg.start,
            end=cfg.end,
            name=f"{cfg.mode}_{label}",
            **overrides,
        )
        res = build_engine(scenario_cfg, bp, mkt, chain).run()
        if res.daily.empty:
            scenario_start = None
            scenario_end = None
        else:
            scenario_start = pd.Timestamp(res.daily.index.min()).date().isoformat()
            scenario_end = pd.Timestamp(res.daily.index.max()).date().isoformat()
        scenario_dir = save(
            res,
            scenario_output_dir(run_dir, label, scenario_start, scenario_end),
        )
        rows.append(
            {
                "scenario": label,
                "strategy": strategy,
                "width": width,
                "width_parameter": (
                    WIDTH_PARAMETERS[strategy] if width is not None else None
                ),
                **res.summary,
                "output": str(scenario_dir),
            }
        )
        daily_curves.append((label, res.daily.copy()))

    comparison_dir = write_comparison_outputs(rows, daily_curves, run_dir)
    run_details.update(
        {
            "status": "completed",
            "completed_at": utc_now(),
            "comparison_directory": str(comparison_dir),
        }
    )
    write_run_details(run_dir, run_details)
    print(pd.DataFrame(rows).set_index("scenario").round(3).to_string())
    print(f"\nComparison files: {comparison_dir}")
    print(f"Saved this trading run to {run_dir}")


if __name__ == "__main__":
    main()
