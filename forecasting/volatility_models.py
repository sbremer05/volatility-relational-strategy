"""
Benchmark forecasters.

Each returns a Series `pred_var`: forecast of annualized realized variance over the next
`horizon` trading days, indexed by forecast date (information through close of that date).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from config import TRADING_DAYS
from forecasting.feature_engineering import (_iv_series, forward_log_var, log_returns, realized_log_var)
from forecasting.spec import ContextSpec


def hist_rv(mkt: pd.DataFrame, spec: ContextSpec) -> pd.Series:
    """
    Naive: next-h-day variance = trailing h-day realized variance.
    """
    r = log_returns(mkt["close"])
    return (TRADING_DAYS * (r ** 2).rolling(spec.horizon).mean()).rename("hist_rv")


def ewma(mkt: pd.DataFrame, spec: ContextSpec, lam: float = 0.94) -> pd.Series:
    """
    RiskMetrics EWMA variance, flat forecast over the horizon.
    """
    r = log_returns(mkt["close"]).fillna(0.0)
    v = (r ** 2).ewm(alpha = 1 - lam, adjust = False).mean() * TRADING_DAYS
    v.iloc[:20] = np.nan
    return v.rename("ewma")


def implied(mkt: pd.DataFrame, spec: ContextSpec) -> pd.Series:
    """
    The market's own forecast: IV^2 (no variance-risk-premium correction).
    """
    return (_iv_series(mkt, spec.iv_source) ** 2).rename("implied")


def har_ols(mkt: pd.DataFrame, spec: ContextSpec, refit_every: int = 21) -> pd.DataFrame:
    """
    HAR-style OLS on log RV5, log RV21, log RV63 (expanding window, embargoed by horizon).
    """
    r = log_returns(mkt["close"])
    X = pd.DataFrame({f"rv{w}": realized_log_var(r, w) for w in (5, 21, 63)})
    y = forward_log_var(r, spec.horizon)
    Xn, yn = X.to_numpy(), y.to_numpy()
    dates = mkt.index

    out = pd.Series(np.nan, index = dates, name="har")
    # log-variance residual variance (for vol point fcst)
    sd2s = pd.Series(np.nan, index = dates, name="har__sd2")

    start = int(np.searchsorted(dates, pd.Timestamp(spec.test_start)))
    beta = None
    sig2 = None

    for i in range(start, len(dates)):
        if beta is None or (i - start) % refit_every == 0:
            ok = ~np.isnan(Xn[: i - spec.horizon + 1]).any(1) & ~np.isnan(yn[: i - spec.horizon + 1])
            if ok.sum() < spec.min_train:
                continue

            A = np.column_stack([np.ones(ok.sum()), Xn[: i - spec.horizon + 1][ok]])
            b = yn[: i - spec.horizon + 1][ok]

            beta = np.linalg.lstsq(A, b, rcond = None)[0]
            sig2 = float(np.var(b - A @ beta, ddof = A.shape[1]))

        if beta is None or np.isnan(Xn[i]).any():
            continue

        out.iloc[i] = np.exp(beta[0] + Xn[i] @ beta[1:] + 0.5 * sig2)
        sd2s.iloc[i] = sig2

    return pd.concat([out, sd2s], axis = 1)


def garch11(mkt: pd.DataFrame, spec: ContextSpec, refit_every: int = 21) -> pd.Series:
    """
    GARCH(1,1) with Student-t innovations (params re-estimated every `refit_every` days on an expanding
    window; between refits the variance recursion is updated daily with fixed params). h-step forecast is
    the analytic sum of expected daily variances.
    """
    # percent
    r = (log_returns(mkt["close"]) * 100.0).to_numpy()
    dates = mkt.index
    n = len(dates)
    h = spec.horizon

    out = pd.Series(np.nan, index = dates, name = "garch")
    start = int(np.searchsorted(dates, pd.Timestamp(spec.test_start)))
    mu = om = al = be = 0.0
    s2 = None

    for i in range(max(start, 1), n):
        if s2 is None or (i - start) % refit_every == 0:
            data = r[1: i + 1]

            if len(data) < spec.min_train:
                continue

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = arch_model(data, mean = "Constant", vol = "GARCH", p = 1, q = 1, dist = "t").fit(disp = "off", show_warning = False)

            p = res.params
            mu, om, al, be = float(p["mu"]), float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"])
            s2_state = float(np.var(data))

            # re-filter variance with new params
            for t in range(1, i + 1):
                e = r[t] - mu
                s2_state = om + al * e * e + be * s2_state

            # E[sigma^2_{i+1} | info through i]
            s2 = s2_state
        else:
            # roll forward one day
            e = r[i] - mu
            s2 = om + al * e * e + be * s2

        ps = min(al + be, 0.9999)
        V = om / (1 - ps)

        # sum of E[sigma^2_{i+1..i+h}]
        total = h * V + (s2 - V) * (1 - ps ** h) / (1 - ps)
        out.iloc[i] = TRADING_DAYS / h * total / 1e4

    return out


BENCHMARKS = {"hist_rv": hist_rv, "ewma": ewma, "implied": implied, "har": har_ols, "garch": garch11}


def run_benchmarks(mkt: pd.DataFrame, spec: ContextSpec, which = ("hist_rv", "ewma", "implied", "har", "garch")) -> pd.DataFrame:
    """
    Columns = pred_var per model.
    
    A column 'X__sd2' (if present) is the model's log-variance predictive variance, used only to turn a
    mean-variance forecast into a mean-vol forecast (lognormal assumption).
    """
    return pd.concat([BENCHMARKS[k](mkt, spec) for k in which], axis = 1)