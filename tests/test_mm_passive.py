import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest

from trading.config import TradingConfig
from trading.engine import Engine
from trading.mm import mm_quote, passive_fill, relative_uncertainty
from trading.quotes import Quote, SyntheticQuotes

ROOT = Path(__file__).resolve().parents[1]


def _q(bid=0.19, ask=0.21):
    return Quote(("k",), 100.0, pd.Timestamp("2025-02-01"), 1.0, 1.2, 1.1, 0.2, 100.0, 0.02, 0.0, 45, (ask - bid) * 100, bid, ask)


def _bp(scales):
    return pd.DataFrame({"scale": scales, "loc": -3.0, "df": 20.0, "iv": 0.2, "y": np.nan},
                        index=pd.bdate_range("2020-01-01", periods=len(scales)))


CFG = TradingConfig(mm_ref_obs=20, mm_width_gamma=1.0)


def _quote(u_scale, inv=0.0, cfg=CFG):
    bp = _bp([0.8] * 200 + [0.8 * u_scale])
    return mm_quote(bp.iloc[-1], bp, len(bp) - 1, _q(), inv, 1.0, cfg)


def test_quote_sits_at_the_touch_at_normal_uncertainty():
    q = _quote(1.0)
    assert q["bid_vol"] == pytest.approx(0.19) and q["ask_vol"] == pytest.approx(0.21)


def test_width_grows_with_uncertainty_and_leaves_the_market():
    wide = _quote(1.5)
    assert wide["bid_vol"] < 0.19 and wide["ask_vol"] > 0.21
    for side in (1, -1):
        assert passive_fill(wide, side, pd.Timestamp("2025-01-02"), CFG)[0] is False   # outside the market never fills


def test_ask_side_gets_extra_width_only_when_uncertain():
    wide = _quote(1.5)
    assert (wide["ask_vol"] - wide["center_vol"]) > (wide["center_vol"] - wide["bid_vol"])
    calm = _quote(1.0)
    assert (calm["ask_vol"] - calm["center_vol"]) == pytest.approx(calm["center_vol"] - calm["bid_vol"])


def test_inventory_skew_leans_back_toward_flat():
    assert _quote(1.0, inv=0.8)["center_vol"] < _quote(1.0, inv=0.0)["center_vol"] < _quote(1.0, inv=-0.8)["center_vol"]


def test_taker_fill_when_quote_crosses_market():
    q = _quote(1.0)
    q["bid_vol"] = 0.25
    hit, vol, taker = passive_fill(q, 1, pd.Timestamp("2025-01-02"), CFG)
    assert hit and taker and vol == pytest.approx(0.21)          # lifts the offer, does not pay our own higher limit


def test_fill_is_deterministic_per_date_and_side():
    q = _quote(1.0)
    d = pd.Timestamp("2025-03-03")
    assert passive_fill(q, 1, d, CFG) == passive_fill(q, 1, d, CFG)


def test_relative_uncertainty_ignores_future_and_current_scale_in_reference():
    s = [0.8] * 150
    a, b = _bp(s + [1.2]), _bp(s + [1.2, 5.0])
    assert relative_uncertainty(a, 150, CFG) == pytest.approx(relative_uncertainty(b, 150, CFG))
    assert relative_uncertainty(a, 150, CFG) == pytest.approx(1.5)


@pytest.fixture(scope="module")
def run():
    bp = pd.read_csv(ROOT / "outputs/tables/bayes_forecasts_h21.csv", index_col=0, parse_dates=True)
    mkt = pd.read_csv(ROOT / "data/processed/market_daily.csv", index_col=0, parse_dates=True)
    cfg = TradingConfig(strategy="mm_passive", start="2019-01-02", end="2020-12-31")
    return Engine(cfg, bp, mkt, SyntheticQuotes(mkt, bp["iv"], cfg)).run()


def test_mm_pnl_reconciles_and_is_delta_neutral(run):
    d = run.daily
    explained = d[["pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_resid"]].sum(axis=1) - d[["cost_spread", "cost_fees", "cost_hedge"]].sum(axis=1)
    assert np.allclose(explained.iloc[1:], d["day_pnl"].iloc[1:], atol=1e-6)
    live = d[d.n_pos > 0]
    assert ((live["net_delta_opt"] + live["shares"]).abs() <= 5).all()


def test_mm_trades_both_sides_stays_within_vega_caps_and_ends_flat(run):
    d, cfg = run.daily, run.cfg
    assert (run.trades["side"] > 0).any() and (run.trades["side"] < 0).any()
    assert d["gross_vega"].max() <= cfg.max_gross_vega + 1e-6
    assert d["n_pos"].iloc[-1] == 0 and d["shares"].iloc[-1] == 0


def test_hard_stop_halts_permanently():
    bp = pd.read_csv(ROOT / "outputs/tables/bayes_forecasts_h21.csv", index_col=0, parse_dates=True)
    mkt = pd.read_csv(ROOT / "data/processed/market_daily.csv", index_col=0, parse_dates=True)
    cfg = TradingConfig(strategy="always_long", start="2019-01-02", end="2021-12-31", max_total_loss=0.03, capital=250_000)
    d = Engine(cfg, bp, mkt, SyntheticQuotes(mkt, bp["iv"], cfg)).run().daily
    assert d["equity"].min() > 250_000 * 0.85       # loss is capped near the stop (+ one day's slippage), not unbounded
