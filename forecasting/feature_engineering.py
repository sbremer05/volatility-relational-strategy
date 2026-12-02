"""
Features and targets. Every feature at row t uses only data observable at the close of day t.

Units: Everything is in log annualized variance where it is a volatility measure, so coefficients are
directly comparable (e.g. a coefficient of ~1 on log_vix means 'implied variance carries over 1:1').

Target at row t: y_t = log((252 / h) * sum_{i =1..h} r_{t+1}^2) (zero-mean realized variance over the
next h trading days, annualized). NaN for the last h rows (future not yet observed) - these rows are
used only for live prediciotn, never for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import TRADING_DAYS
from forecasting.spec import ContextSpec

_EPS = 1e-10

@dataclass
class FeatureSet:
    """
    Collection of features and targets for a given context spec.
    """

    X: pd.DataFrame         # model input features, indexed by date
    ctx: pd.DataFrame       # all computed columns (superset of Xl iuncludes context-only columns)
    y: pd.Series            # log annualized forward realized variance (NaN in last h rows)
    iv: pd.Series           # implied vol (decimal) from spec.iv_sources, observed at t
    fwd_vol: pd.Series      # realized forward vol (decimal) = exp(y / 2)
    spec: ContextSpec


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def realized_log_var(r: pd.Series, window: int) -> pd.Series:
    """
    Trailing zero-mean realized variance, annualized, logged.
    
    Uses returns up to and including t.
    """
    return np.log(TRADING_DAYS * (r ** 2).rolling(window).mean() + _EPS)


def forward_log_var(r: pd.Series, horizon: int) -> pd.Series:
    """
    log annualized realized variance over returns t+1..t+h (NaN when not fully observed).
    """
    fwd = (r ** 2).rolling(horizon).mean().shift(-horizon)
    return np.log(TRADING_DAYS * fwd + _EPS).where(fwd.notna())


def _iv_series(mkt: pd.DataFrame, source: str) -> pd.Series:
    if source == "VIX":
        return mkt["vix"] / 100.0
    elif source == "SPY_IV":
        return mkt["iv_spy"]
    raise ValueError(f"iv_source must be 'VIX' or 'SPY_IV', got {source}")


def build_features(mkt: pd.DataFrame, spec: ContextSpec) -> FeatureSet:
    """
    Build features and targets for a given context spec.
    """
    r = log_returns(mkt["close"])
    F = pd.DataFrame(index = mkt.index)

    for w in spec.rv_windows:
        F[f"log_rv{w}"] = realized_log_var(r, w)

    if "log_rv21" not in F:
        # Always computed (spread / similarity)
        F["log_rv21"] = realized_log_var(r, 21)

    log_vix = np.log((mkt["vix"] / 100.0) ** 2)

    F["log_vix"] = log_vix

    if spec.use_spy_iv:
        # Always computed (similarity / regime)
        F["log_iv_spy"] = np.log(mkt["iv_spy"] ** 2)

    iv = _iv_series(mkt, spec.iv_source)
    if spec.use_iv_rv_spread:
        F["iv_rv_spread"] = np.log(iv ** 2) - F["log_rv21"]

    for w in spec.vix_change_windows:
        F[f"dlog_vix{w}"] = log_vix.diff(w)

    for w in spec.return_windows:
        F[f"ret{w}"] = np.log(mkt["close"] / mkt["close"].shift(w))

    if spec.use_abs_return:
        F["abs_ret1"] = r.abs()

    # drawdown is always computed (default 252d) so it can serve as a context feature
    F["drawdown"] = mkt["close"] / mkt["close"].rolling(spec.drawdown_window or 252, min_periods = 60).max() - 1.0

    if spec.vol_of_vol_window:
        F["vol_of_vol"] = log_vix.diff().rolling(spec.vol_of_vol_window).std()

    if spec.range_vol_window:
        high_low = np.log(mkt["high"] / mkt["low"]) ** 2 / (4 * np.log(2))
        F["log-parkinson"] = np.log(TRADING_DAYS * high_low.rolling(spec.range_vol_window).mean() + _EPS)
    
    if spec.downside_window:
        down = np.minimum(r, 0.0) ** 2
        F["log_downside"] = np.log(TRADING_DAYS * down.rolling(spec.downside_window).mean() + _EPS)
    
    if spec.similarity_bandwidth:
        missing = [c for c in spec.similarity_features if c not in F.columns]
        if missing:
            raise ValueError(
                f"similarity_features {missing} are not computed under this spec. "
                f"Available: {list(F.columns)}"
            )

    # model inputs = everyrhing except columns that exist only to define context
    drop = []
    if not spec.use_vix:
        drop.append("log_vix")
    if 21 not in spec.rv_windows:
        drop.append("log_rv21")
    if not spec.drawdown_window:
        drop.append("drawdown")
    X = F.drop(columns = drop)

    y = forward_log_var(r, spec.horizon)
    fwd_vol = np.exp(y / 2.0)

    return FeatureSet(
        X = X,
        ctx = F,
        y = y.rename("y"),
        iv = iv.rename("iv"),
        fwd_vol = fwd_vol.rename("fwd_vol"),
        spec = spec,
    )