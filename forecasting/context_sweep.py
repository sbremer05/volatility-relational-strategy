"""
Sweep ContextSpec fields (horizon, windows, decay, ...) and rank by out-of-sample loss.

Two periods guard against over-tuning on the sweep itself:
    sel_*   : forecasts from spec.test_start up to `holdout_start`  -> use these to choose a context
    hold_*  : forecasts from `holdout_start` on                     -> look at these once to confirm
All specs within the same horizon are scored on the identical set of dates.
Skill vs 'implied' (1 - qlike/qlike_implied) is comparable across horizons.
"""

from __future__ import annotations

import itertools
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import TABLE_DIR
from forecasting.evaluation import bayes_log_sd2, bayes_pred_var, point_metrics, prob_metrics
from forecasting.feature_engineering import build_features
from forecasting.run_output import write_run_details
from forecasting.spec import ContextSpec
from forecasting.volatility_models import implied
from forecasting.walkforward import walk_forward_bayes

_TUPLE_FIELDS = {"rv_windows", "return_windows", "vix_change_windows", "similarity_features"}


def _coerce(field: str, v):
    if field in _TUPLE_FIELDS and isinstance(v, (list, tuple)):
        return tuple(v)
    
    return v


def expand_grid(base: ContextSpec, grid: Dict[str, list]) -> List[ContextSpec]:
    keys = list(grid)
    specs = []

    for combo in itertools.product(*[grid[k] for k in keys]):
        kw = {k: _coerce(k, v) for k, v in zip(keys, combo)}
        label = ",".join(f"{k}={'/'.join(map(str, v)) if isinstance(v, tuple) else v}" for k, v in kw.items())
        specs.append(base.with_(name = label, **kw))

    return specs


def _score(bp: pd.DataFrame, impl: pd.Series) -> dict:
    d = bp.dropna(subset = ["y"])
    if len(d) < 30:
        return {}

    av = np.exp(d["y"])
    m = point_metrics(bayes_pred_var(d), av, log_sd2 = bayes_log_sd2(d))
    m.update(prob_metrics(d))

    mi = point_metrics(impl.reindex(d.index), av)
    m["qlike_skill_vs_implied"] = 1 - m["qlike"] / mi["qlike"]
    m["rmse_skill_vs_implied"] = 1 - m["rmse_vol"] / mi["rmse_vol"]

    return m


def run_sweep(
    mkt: pd.DataFrame,
    specs: List[ContextSpec],
    holdout_start: str = "2024-01-01",
    verbose: bool = True,
    output_dir: Path | None = None
) -> pd.DataFrame:
    cache = {}
    results = []
    trial_dirs = {}
    trial_details = {}

    if output_dir is not None:
        output_dir.mkdir(parents = True, exist_ok = True)

    for k, spec in enumerate(specs):
        trial_number = k + 1
        trial_dir = None
        if output_dir is not None:
            safe_name = "".join(
                char if char.isalnum() or char in "._-" else "_"
                for char in (spec.name or "trial")
            ).strip("._-")[:80] or "trial"
            trial_dir = output_dir / f"trial_{trial_number:03d}_{safe_name}"
            trial_dir.mkdir(parents = True, exist_ok = False)
            trial_dirs[trial_number] = trial_dir
            trial_details[trial_number] = {
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "command": "sweep_trial",
                "trial_number": trial_number,
                "name": spec.name,
                "holdout_start": holdout_start,
                "spec": spec.to_dict(),
            }
            write_run_details(trial_dir, trial_details[trial_number])

        key = spec.feature_key()
        if key not in cache:
            cache[key] = build_features(mkt, spec)

        fs = cache[key]
        fs = type(fs)(
            X = fs.X,
            ctx = fs.ctx,
            y = fs.y,
            iv = fs.iv,
            fwd_vol = fs.fwd_vol,
            spec = spec
        )

        bp = walk_forward_bayes(fs)
        results.append((trial_number, spec, bp))

        if trial_dir is not None:
            bp.to_csv(trial_dir / "bayes_forecasts.csv", index_label = "date")
            trial_details[trial_number].update({
                "status": "forecast_completed",
                "forecast_completed_at": datetime.now(timezone.utc).isoformat(),
                "forecast_count": len(bp),
                "scored_forecast_count": int(bp["y"].notna().sum()),
            })
            write_run_details(trial_dir, trial_details[trial_number])

        if verbose:
            print(f"[{k + 1}/{len(specs)}] {spec.name}  ({len(bp)} forecasts)", flush = True)

    rows = []
    hs = pd.Timestamp(holdout_start)

    for h in sorted({s.horizon for _, s, _ in results}):
        group = [(i, s, b) for i, s, b in results if s.horizon == h]
        common = None

        for _, _, b in group:
            idx = b.dropna(subset = ["y"]).index
            common = idx if common is None else common.intersection(idx)


        for trial_number, s, b in group:
            impl = implied(mkt, s)
            b = b.loc[common]

            row = {"name": s.name, "horizon": s.horizon}
            row.update({
                k: v for k, v in s.to_dict().items()
                if k in (
                    "rv_windows",
                    "train_window",
                    "half_life",
                    "similarity_bandwidth",
                    "regime",
                    "prior_precision",
                    "likelihood_power",
                    "iv_source"
                )
            })

            for tag, part in (
                ("sel", b[b.index < hs]),
                ("hold", b[b.index >= hs])
            ):
                for mk, mv in _score(part, impl).items():
                    row[f"{tag}_{mk}"] = mv

            rows.append(row)

            if output_dir is not None:
                trial_dir = trial_dirs[trial_number]
                pd.DataFrame([row]).to_csv(trial_dir / "trial_metrics.csv", index = False)
                trial_details[trial_number].update({
                    "status": "completed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "common_dates": {
                        "start": common.min().isoformat() if len(common) else None,
                        "end": common.max().isoformat() if len(common) else None,
                        "count": len(common),
                    },
                })
                write_run_details(trial_dir, trial_details[trial_number])

    df = pd.DataFrame(rows)
    return df.sort_values(["horizon", "sel_qlike"]).reset_index(drop = True)


def save_sweep(df: pd.DataFrame, name: str = "sweep", output_dir: Path = TABLE_DIR) -> Path:
    output_dir.mkdir(parents = True, exist_ok = True)
    p = output_dir / f"{name}.csv"
    df.to_csv(p, index = False)
    return p