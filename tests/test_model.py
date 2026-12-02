import numpy as np
import pandas as pd
from scipy import stats

from forecasting import ContextSpec
from forecasting.bayesian_model import fit_nig, predict_nig, predictive_sd2, prob_exceed
from forecasting.evaluation import dm_test, prob_metrics, qlike_series
from forecasting.feature_engineering import build_features, forward_log_var, log_returns
from forecasting.walkforward import _ensure_kish, fit_at, kish_n, walk_forward_bayes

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


def test_prediction_truncation_invariant(mkt):
    """
    The forecast made at date i is identical if all data after i is deleted.
    """
    i = 1300
    fs_full = build_features(mkt, SPEC)
    fs_cut = build_features(mkt.iloc[:i + 1], SPEC)
    for spec in (
        SPEC,
        SPEC.with_(train_window = 400, half_life = 120),
        SPEC.with_(similarity_bandwidth = 1.0),
        SPEC.with_(regime="vix_terciles")
    ):
        a = build_features(mkt, spec); b = build_features(mkt.iloc[:i + 1], spec)
        pa, pb = fit_at(a, i), fit_at(b, i)
        qa, qb = predict_nig(pa, a.X.to_numpy()[i]), predict_nig(pb, b.X.to_numpy()[i])

        assert np.allclose([qa["loc"], qa["scale"], qa["df"]], [qb["loc"], qb["scale"], qb["df"]]), spec


def test_kish_guard():
    w = np.zeros(500); w[:3] = 1.0; w += 1e-9
    assert kish_n(w) < 5

    w2 = _ensure_kish(w, 100)
    assert kish_n(w2) >= 99.9


def test_walk_forward_runs_and_shapes(mkt):
    fs = build_features(mkt, SPEC.with_(eval_every = 5))
    bp = walk_forward_bayes(fs)

    assert len(bp) > 100 and {"loc", "scale", "df", "y", "iv"} <= set(bp.columns)
    assert (bp["scale"] > 0).all()


def test_walk_forward_runs_and_shapes(mkt):
    fs = build_features(mkt, SPEC.with_(eval_every=5))
    bp = walk_forward_bayes(fs)
    assert len(bp) > 100 and {"loc", "scale", "df", "y", "iv"} <= set(bp.columns)
    assert (bp["scale"] > 0).all()
    pm = prob_metrics(bp.dropna(subset=["y"]))
    assert 0.5 < pm["cov80"] < 0.99



def test_qlike_and_dm():
    s = pd.Series([1.0, 2.0, 3.0])
    assert qlike_series(s, s).abs().sum() < 1e-12
    assert (qlike_series(s * 2, s) > 0).all()
    rng = np.random.default_rng(0)
    a = pd.Series(rng.standard_normal(500)); b = a + 0.5
    assert dm_test(a, b, 1)["dm"] < -5