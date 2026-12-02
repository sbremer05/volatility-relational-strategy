import numpy as np
import pandas as pd
from scipy import stats

from config import ContextSpec
from src.bayesian_model import fit_nig, predict_nig, predictive_sd2, prob_exceed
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


def test_nig_recovers_coefficients_and_is_calibrated():
    rng = np.random.default_rng(1)
    n = 4000
    X = rng.standard_normal((n, 3))
    beta = np.array([0.8, -0.5, 0.0])
    y = 2.0 + X @ beta + 0.7 * rng.standard_normal(n)
    post = fit_nig(X[:3000], y[:3000], None, ["a", "b", "c"], prior_precision = 1.0, power = 1.0)
    est = post.mu[1:] / post.x_std

    assert np.allclose(est, beta, atol = 0.05)

    cov = []
    for i in range(3000, n):
        p = predict_nig(post, X[i])
        cov.append(abs(y[i] - p["loc"]) <= stats.t.ppf(0.9, p["df"]) * p["scale"])

    assert abs(np.mean(cov) - 0.8) < 0.04


def test_power_tempering_widens_predictive():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((500, 2)); y = X[:, 0] + rng.standard_normal(500)
    pa, pb = fit_nig(X, y, None, ["a", "b"], power = 1.0), fit_nig(X, y, None, ["a", "b"], power = 1 / 21)
    a, b = predict_nig(pa, X[0]), predict_nig(pb, X[0])

    # heavier tails
    assert b["df"] < a["df"]
    # wider predictive
    assert predictive_sd2(b["scale"], b["df"]) > predictive_sd2(a["scale"], a["df"])
    # more coef uncertainty
    assert min(s for _, _, s in pb.coef_table()) > min(s for _, _, s in pa.coef_table())


def test_prob_exceed_monotone():
    p = prob_exceed(0.0, 1.0, 10, np.array([-1.0, 0.0, 1.0]))
    assert p[0] > p[1] > p[2] and abs(p[1] - 0.5) < 1e-9