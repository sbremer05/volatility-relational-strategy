"""
Loss functions and evaluation tables.

Losses (all computed out-of-sample, per forecast date, then averaged):
  qlike         : actual/pred - log(actual/pred) - 1   on variance. The standard volatility loss: robust to
                 noisy proxies and penalizes under-prediction more than over-prediction (matters for risk).
  rmse_vol      : sqrt(mean((pred_vol - actual_vol)^2)), vol decimal (0.01 = 1 vol point).
  mae_vol       : mean absolute vol error.
  rmse_logvar   : RMSE on log annualized variance (what the Bayesian model is fit on).
  bias_logvar   : mean(log pred - log actual). Positive = over-forecasting.

Probabilistic (Bayesian model only):
  nlpd          : negative log predictive density of the realized log-variance (lower = better; proper score).
  cov50/80/90/95: share of outcomes inside the central X% predictive interval (should be ~X).
  pit_ks        : KS distance of the probability integral transform from uniform (0 = perfectly calibrated).

Skill scores (comparable across horizons): 1 - loss_model / loss_reference. > 0 means better than reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from forecasting.bayesian_model import predictive_mean_var, predictive_sd2

LEVELS = (0.50, 0.80, 0.90, 0.95)


def qlike_series(pred_var, actual_var) -> pd.Series:
    ratio = actual_var / pred_var
    return ratio - np.log(ratio) - 1.0


def point_metrics(pred_var: pd.Series, actual_var: pd.Series, log_sd2: pd.Series | None = None) -> dict:
    """
    pred_var = forecast mean of realized variance (the QLIKE-optimal object).
    
    For vol-scale losses the right point forecast is the mean of vol; if the model is lognormal
    with log-variance variance s2 that is sqrt(pred_var) * exp(-s2/8).
    
    Models without a distribution use sqrt(pred_var).
    """
    cols = [pred_var.rename("p"), actual_var.rename("a")]
    if log_sd2 is not None:
        cols.append(log_sd2.rename("s2"))

    d = pd.concat(cols, axis = 1).dropna(subset = ["p", "a"])
    d = d[(d.p > 0) & (d.a > 0)]

    pv = np.sqrt(d.p) * (np.exp(-d["s2"] / 8.0) if log_sd2 is not None else 1.0)
    av = np.sqrt(d.a)

    return {
        "n": len(d),
        "qlike": float(qlike_series(d.p, d.a).mean()),
        "rmse_vol": float(np.sqrt(((pv - av) ** 2).mean())),
        "mae_vol": float((pv - av).abs().mean()),
        "rmse_logvar": float(np.sqrt(((np.log(d.p) - 0.5 * (d["s2"] if log_sd2 is not None else 0) - np.log(d.a)) ** 2).mean())),
        "bias_logvar": float((np.log(d.p) - 0.5 * (d["s2"] if log_sd2 is not None else 0) - np.log(d.a)).mean()),
    }


def bayes_pred_var(bp: pd.DataFrame) -> pd.Series:
    return pd.Series(predictive_mean_var(bp["loc"], bp["scale"], bp["df"]), index=bp.index, name = "bayes")


def bayes_log_sd2(bp: pd.DataFrame) -> pd.Series:
    return pd.Series(predictive_sd2(bp["scale"], bp["df"]), index = bp.index, name="s2")


def prob_metrics(bp: pd.DataFrame) -> dict:
    d = bp.dropna(subset = ["y"])
    if d.empty:
        return {}
    
    z = (d["y"] - d["loc"]) / d["scale"]
    out = {"nlpd": float(-(stats.t.logpdf(z, d["df"]) - np.log(d["scale"])).mean())}

    for lv in LEVELS:
        q = stats.t.ppf(0.5 + lv / 2, d["df"])
        out[f"cov{int(lv * 100)}"] = float((z.abs() <= q).mean())

    pit = stats.t.cdf(z, d["df"])
    out["pit_ks"] = float(stats.kstest(pit, "uniform").statistic)
    out["mean_pred_sd"] = float(d["scale"].mean())

    return out


def actual_var_from_y(y: pd.Series) -> pd.Series:
    return np.exp(y)


def compare_models(preds: pd.DataFrame, y: pd.Series, bayes: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per model, evaluated on the common set of dates.
    
    `preds` columns = pred_var per model.
    """
    P = preds.copy()
    if bayes is not None:
        P["bayes"] = bayes_pred_var(bayes)
        P["bayes__sd2"] = bayes_log_sd2(bayes)

    P = P.join(y.rename("y"), how = "inner").dropna()
    av = np.exp(P["y"])
    rows = {}

    for c in P.columns.drop("y"):
        if c.endswith("__sd2"):
            continue

        rows[c] = point_metrics(P[c], av, P[c + "__sd2"] if c + "__sd2" in P else None)
    
    T = pd.DataFrame(rows).T
    if bayes is not None:
        pm = prob_metrics(bayes.loc[P.index])

        for k, v in pm.items():
            T.loc["bayes", k] = v

    for ref in ("implied", "hist_rv"):
        if ref in T.index:
            T[f"qlike_skill_vs_{ref}"] = 1 - T["qlike"] / T.loc[ref, "qlike"]
            T[f"rmse_skill_vs_{ref}"] = 1 - T["rmse_vol"] / T.loc[ref, "rmse_vol"]

    return T
    


def dm_test(loss_a: pd.Series, loss_b: pd.Series, horizon: int) -> dict:
    """
    Diebold-Mariano on d = loss_a - loss_b with Newey-West variance (lag = horizon-1) because h-day
    targets overlap.
    
    Negative statistic => model A has lower loss (better).
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    if n < 30:
        return {"dm": np.nan, "p": np.nan, "n": n}
    
    dc = d - d.mean()
    lrv = float(dc @ dc) / n

    for k in range(1, max(horizon, 1)):
        w = 1 - k / horizon
        lrv += 2 * w * float(dc[k:] @ dc[:-k]) / n

    se = np.sqrt(max(lrv, 1e-18) / n)
    t = d.mean() / se

    return {"dm": float(t), "p": float(2 * stats.norm.sf(abs(t))), "n": n}


def regime_table(bayes: pd.DataFrame, mkt: pd.DataFrame, preds: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Performance + variance-risk-premium by VIX regime at forecast time (fixed edges, no look-ahead).
    """
    d = bayes.dropna(subset = ["y"]).copy()
    d["vix"] = mkt["vix"].reindex(d.index)
    d["regime"] = pd.cut(d["vix"], [0, 15, 20, 30, 1e9], labels=["VIX<15", "15-20", "20-30", ">30"])
    d["av"] = np.exp(d["y"])
    d["bayes_var"] = predictive_mean_var(d["loc"], d["scale"], d["df"])
    z = (d["y"] - d["loc"]) / d["scale"]
    d["in80"] = z.abs() <= stats.t.ppf(0.9, d["df"])
    rows = []

    for name, g in d.groupby("regime", observed=True):
        rows.append({
            "regime": name, "n": len(g),
            "mean_realized_vol": float(np.sqrt(g.av).mean()),
            "mean_implied_vol": float(g.iv.mean()),
            "mean_VRP_volpts(IV-RV)": float((g.iv - np.sqrt(g.av)).mean() * 100),
            "implied_qlike": float(qlike_series(g.iv ** 2, g.av).mean()),
            "bayes_qlike": float(qlike_series(g.bayes_var, g.av).mean()),
            "bayes_rmse_vol": float(np.sqrt(((np.sqrt(g.bayes_var) - np.sqrt(g.av)) ** 2).mean())),
            "bayes_cov80": float(g.in80.mean()),
            "mean_pred_sd_logvar": float(g.scale.mean()),
        })
        
    return pd.DataFrame(rows).set_index("regime")
