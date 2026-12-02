import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest


def make_market(n=1600, seed=0):
    """
    Synthetic market with persistent stochastic vol; VIX/IV are noisy functions of latent vol.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods = n)
    lv = np.zeros(n)

    for t in range(1, n):
        lv[t] = 0.97 * lv[t - 1] + 0.12 * rng.standard_normal()
        
    vol = 0.15 * np.exp(lv)
    r = vol / np.sqrt(252) * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(r))
    rngl = np.abs(rng.standard_normal(n)) * vol / np.sqrt(252)
    mkt = pd.DataFrame({
        "open": close,
        "close": close,
        "high": close * np.exp(rngl),
        "low": close * np.exp(-rngl),
        "volume": 1e6
    }, index = dates)
    
    mkt["vix"] = 100 * vol * np.exp(0.1 * rng.standard_normal(n)) * 1.05
    mkt["iv_spy"] = mkt["vix"] / 100 * np.exp(0.03 * rng.standard_normal(n))
    mkt["rate"], mkt["div_yield"], mkt["tr_ret"] = 0.02, 0.012, 0.0
    return mkt


@pytest.fixture(scope="session")
def mkt():
    return make_market()
