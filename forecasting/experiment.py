"""
Run one ContextSpec end-to-end

features -> Bayesian walk-forward -> benchmarks -> metrics
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from forecasting.evaluation import bayes_pred_var, compare_models, regime_table
from forecasting.feature_engineering import FeatureSet, build_features
from forecasting.spec import ContextSpec
from forecasting.volatility_models import run_benchmarks
from forecasting.walkforward import walk_forward_bayes


@dataclass
class SuiteResult:
    spec: ContextSpec
    fs: FeatureSet
    bayes: pd.DataFrame          # predictive Student-t params per date (+ y, iv)
    benchmarks: pd.DataFrame     # pred_var per benchmark per date
    metrics: pd.DataFrame        # comparison table on common dates
    regimes: pd.DataFrame


def run_suite(
    mkt: pd.DataFrame,
    spec: ContextSpec,
    benchmarks = ("hist_rv", "ewma", "implied", "har", "garch")
) -> SuiteResult:
    fs = build_features(mkt, spec)
    bayes = walk_forward_bayes(fs)
    bm = run_benchmarks(mkt, spec, benchmarks) if benchmarks else pd.DataFrame(index = bayes.index)
    metrics = compare_models(bm.reindex(bayes.index), fs.y, bayes)
    regimes = regime_table(bayes, mkt)
    
    return SuiteResult(spec, fs, bayes, bm, metrics, regimes)