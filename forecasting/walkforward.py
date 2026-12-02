"""
Walk-forward (expanding / rolling / decayed / similarity-weighted) Bayesian forecasting.

At each forecast date i the model is refit using ONLY rows whose target is fully observed by the close
of day i, i.e. positions j <= i - horizon. This 'embargo' is what prevents look-ahead through the
overlapping forward window. Features at i are observable at close of i.

Training-weight recipe (all multiplicative, all optional, set in ContextSpec):
    w_j = decay(age) * similarity(context_j vs context_i) * regime_match(j, i)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.bayesian_model import Posterior, fit_nig, predict_nig
from forecasting.feature_engineering import FeatureSet
from forecasting.spec import ContextSpec


def _power(spec: ContextSpec) -> float:
    return 1.0 / spec.horizon if spec.likelihood_power == "auto" else float(spec.likelihood_power)


def kish_n(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


def _ensure_kish(w: np.ndarray, min_eff: float) -> np.ndarray:
    """
    If the weights are so concentrated that the effective sample size < min_eff, blend toward uniform
    (smallest blend that reaches min_eff).
    
    Prevents degenerate fits from tiny kernels / short half-lives.
    """
    min_eff = min(min_eff, len(w))
    if kish_n(w) >= min_eff:
        return w
    
    base = w / w.mean()
    lo, hi = 0.0, 1.0
    for _ in range(30):
        m = (lo + hi) / 2

        if kish_n((1 - m) * base + m) >= min_eff:
            hi = m
        else:
            lo = m

    return (1 - hi) * base + hi


def _weights(spec: ContextSpec, ctx: pd.DataFrame, idx: np.ndarray, i: int) -> np.ndarray:
    w = np.ones(len(idx))

    if spec.half_life:
        w *= 0.5 ** ((i - idx) / spec.half_life)

    if spec.similarity_bandwidth:
        C = ctx[list(spec.similarity_features)].to_numpy()
        tr = C[idx]
        mu, sd = tr.mean(0), tr.std(0) + 1e-12
        d2 = (((tr - mu) / sd - (C[i] - mu) / sd) ** 2).mean(1)
        w *= np.exp(-0.5 * d2 / spec.similarity_bandwidth ** 2)

    if spec.regime == "vix_terciles":
        lv = ctx["log_vix"].to_numpy()
        q1, q2 = np.quantile(lv[idx], [1 / 3, 2 / 3])
        bucket = lambda v: np.digitize(v, [q1, q2])
        same = bucket(lv[idx]) == bucket(lv[i])
        w *= np.where(same, 1.0, spec.regime_other_weight)
    elif spec.regime is not None:
        raise ValueError(f"unknown regime {spec.regime!r}")
    
    return _ensure_kish(w, spec.min_effective_obs)


def fit_at(fs: FeatureSet, i: int) -> Posterior | None:
    """
    Fit the posterior as of the close of position i.
    
    Returns None if not enough usable history.
    """
    spec = fs.spec
    X, y = fs.X.to_numpy(), fs.y.to_numpy()
    valid = ~np.isnan(X).any(1) & ~np.isnan(y)
    idx = np.where(valid[: i - spec.horizon + 1])[0]

    if spec.train_window:
        idx = idx[-spec.train_window:]

    if len(idx) < spec.min_train:
        return None
    
    w = _weights(spec, fs.ctx, idx, i)
    return fit_nig(X[idx], y[idx], w, list(fs.X.columns), spec.prior_precision, spec.a0, spec.b0, _power(spec))


def walk_forward_bayes(fs: FeatureSet) -> pd.DataFrame:
    """
    Out-of-sample predictive distributions.
    
    Columns:
        - loc,
        - scale,
        - df (Student-t on log ann. variance),
        - y (realized, NaN if unobserved),
        - iv,
        - n_train_eff
    """
    spec = fs.spec
    X = fs.X.to_numpy()
    dates = fs.X.index
    start = int(np.searchsorted(dates, pd.Timestamp(spec.test_start)))
    rows = []

    for i in range(start, len(dates), spec.eval_every):
        if np.isnan(X[i]).any():
            continue

        post = fit_at(fs, i)
        if post is None:
            continue

        p = predict_nig(post, X[i])
        p["date"], p["n_eff"] = dates[i], post.n_eff
        rows.append(p)

    out = pd.DataFrame(rows).set_index("date")
    out["y"], out["iv"] = fs.y.reindex(out.index), fs.iv.reindex(out.index)
    return out


def explain_latest(fs: FeatureSet, i: int = -1) -> dict:
    """
    Posterior coefficients + predictive distribution at the latest (or a given) row.
    """
    i = i % len(fs.X)
    post = fit_at(fs, i)

    if post is None:
        raise ValueError("Not enough history to fit at that row.")
    
    pred = predict_nig(post, fs.X.to_numpy()[i])
    return {
        "date": fs.X.index[i],
        "posterior": post,
        "pred": pred,
        "coefs": post.coef_table()
    }
