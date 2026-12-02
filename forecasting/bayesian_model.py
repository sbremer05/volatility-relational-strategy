"""
Bayesian linear regression with Normal-Inverse-Gamma prior (closed form, no MCMC).

Model:   y | beta, s2   ~ N(X beta, s2 / w_i)     (w_i = per-observation weight; see walkforward.py)
         beta | s2      ~ N(0, s2 / Lambda0)       Lmabda0 = diags(~0 for intercept, prior_precision otherwise)
         s2             ~ Inv-Gamma(a0, b0)

Posterior and predictive are closed-form:
    Lambda_n = Lambda0 + k X'WX ; mu_n = Lambda_n^-1 k X'Wy
    a_n = a0 + k * sum(w) / 2   ; b_n = b0 + 1/2 (k y'Wy - mu_n' Lambda_n mu_n)
    y_new ~ Student-t(df = 2 a_n, loc = x' mu_n, scale^2 = (b_n / a_n)(1 + x' Lambda_n^-1 x))

k = 'likelihood power' (tempering). Our targets overlap (consecutive h-day windows share h-1 days),
so n observations carry roughly n/h independent pieces of information. k = 1/h ('auto') stops the
model from being overconfident. Check calibration (coverage tables) and tune k if you disagree.

Features are standardized with the training sample's (weighted) mean/std - no test-set leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import stats


@dataclass
class Posterior:
    mu: np.ndarray      # posterior mean coefficients on standardized features (index 0 = intercept)
    Lambda: np.ndarray  # posterior precision (up to s2)
    a: float
    b: float
    x_mean: np.ndarray
    x_std: np.ndarray
    n_eff: float
    feature_names: list


    def coef_table(self) -> list:
        """
        (name, posterior mean, posterior sd) for each coefficient on standardized features.
        """
        cov = np.linalg.inv(self.Lambda) * (self.b / self.a)
        sd = np.sqrt(np.diag(cov))
        names = ["intercept"] + list(self.feature_names)

        return list(zip(names, self.mu.tolist(), sd.tolist()))


def fit_nig(
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray],
    feature_names: list,
    prior_precision: float = 1.0,
    a0: float = 2.0,
    b0: float = 0.5,
    power: float = 1.0
) -> Posterior:
    n, p = X.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype = float)
    sw = w.sum()
    mean = (w[:, None] * X).sum(0) / sw
    var = (w[:, None] * (X - mean) ** 2).sum(0) / sw
    std = np.sqrt(np.maximum(var, 1e-12))
    Z = (X - mean) / std
    Zc = np.column_stack([np.ones(n), Z])

    L0 = np.diag([1e-8] + [prior_precision] * p)
    ZW = Zc * w[:, None]
    Lam = L0 + power * Zc.T @ ZW
    rhs = power * ZW.T @ y
    mu = np.linalg.solve(Lam, rhs)
    a_n = a0 + power * sw / 2.0
    b_n = b0 + 0.5 * (power * float((w * y * y).sum()) - float(mu @ Lam @ mu))
    b_n = max(b_n, 1e-9)
    
    return Posterior(
        mu = mu,
        Lambda = Lam,
        a = a_n,
        b = b_n,
        x_mean = mean,
        x_std = std,
        n_eff = sw,
        feature_names = feature_names
    )


def predict_nig(post: Posterior, x: np.ndarray) -> dict:
    """Predictive Student-t for a single feature vector x (raw, unstandardized)."""
    z = np.concatenate([[1.0], (x - post.x_mean) / post.x_std])
    loc = float(z @ post.mu)
    quad = float(z @ np.linalg.solve(post.Lambda, z))
    scale = float(np.sqrt(post.b / post.a * (1.0 + quad)))
    return {"loc": loc, "scale": scale, "df": 2.0 * post.a}


def prob_exceed(loc, scale, df, threshold_log_var) -> np.ndarray:
    """
    P(y > threshold) under the predictive Student-t.
    
    Use threshold = log(IV^2) for P(RV^2 > IV^2).
    """
    return stats.t.sf((np.asarray(threshold_log_var) - loc) / scale, df)


def predictive_sd2(scale, df) -> np.ndarray:
    """
    Variance of the predictive Student-t (capped for df <= 2.2).
    """
    df = np.asarray(df, dtype = float)
    return np.asarray(scale) ** 2 * np.where(df > 2.2, df / (df - 2.0), 1.1)


def predictive_mean_var(loc, scale, df) -> np.ndarray:
    """
    Mean of exp(y) under the predictive (the right object for QLIKE / variance forecasts).
    Student-t has no finite exp-moment, so use the lognormal approximation exp(loc + 0.5 * sd^2),
    where sd^2 = scale^2 * df / (df - 2) (capped for df <= 2).
    """
    return np.exp(np.asarray(loc) + 0.5 * predictive_sd2(scale, df))