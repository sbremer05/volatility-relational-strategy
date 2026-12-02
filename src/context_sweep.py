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
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import ContextSpec, TABLE_DIR
from src.evaluation import bayes_log_sd2, bayes_pred_var, point_metrics, prob_metrics
from src.feature_engineering import build_features
from src.volatility_models import implied
from src.walkforward import walk_forward_bayes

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
    m = point_metrics(bayes_pred_var(d), av = bayes_log_sd2(d))
    m.update(prob_metrics(d))

    mi = point_metrics(impl.reindex(d.index), av)
    m["qlike_skill_vs_implied"] = 1 - m["qlike"] / mi["qlike"]
    m["rmse_skill_vs_implied"] = 1 - m["rmse_vol"] / mi["rmse_vol"]

    return m


def run_sweep(
    mkt: pd.DataFrame,
    specs: List[ContextSpec],
    holdout_start: str = "2024-01-01",
    verbose: bool = True
) -> pd.DataFrame:
    cache = {}
    results = []

    for k, spec in enumerate(specs):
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
        results.append((spec, bp))

        if verbose:
            print(f"[{k + 1}/{len(specs)}] {spec.name}  ({len(bp)} forecasts)", flush = True)

    rows = []
    hs = pd.Timestamp(holdout_start)

    for h in sorted({s.horizon for s, _ in results}):
        group = [(s, b) for s, b in results if s.horizon == h]
        common = None

        for _, b in group:
            idx = b.dropna(subset = ["y"]).index
            common = idx if common is None else common.intersection(idx)


        for s, b in group:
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
                    "prior_decision",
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

        df = pd.DataFrame(rows)
        return df.sort_values(["horizon", "sel_qlike"]).reset_index(drop = True)


def save_sweep(df: pd.DataFrame, name: str = "sweep") -> Path:
    TABLE_DIR.mkdir(parents = True, exist_ok = True)
    p = TABLE_DIR / f"{name}.csv"
    df.to_csv(p, index = False)
    return p