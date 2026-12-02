import numpy as np
import pandas as pd

from config import ContextSpec

from src.feature_engineering import build_features, forward_log_var, log_returns

SPEC = ContextSpec(min_train = 300, test_start = "2016-01-01", horizon = 10)

def test_features_truncation_invariant(mkt):
    """
    Features at date t must not change when future data is removed.
    """
    full = build_features(mkt, SPEC).X
    cut = 1200
    part = build_features(mkt.iloc[:cut], SPEC).X
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact = False, rtol = 1e-12, atol = 1e-12)


def test_target_uses_only_future(mkt):
    r = log_returns(mkt["close"])
    y = forward_log_var(r, 10)
    t = 500
    manual = np.log(252 / 10 * (r.iloc[t + 1:t + 11] ** 2).sum())
    # small epsilon inside the log
    assert abs(y.iloc[t] - manual) < 1e-6
    assert y.iloc[-10:].isna().all()