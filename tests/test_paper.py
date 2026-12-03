import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest

from paper.gateway import MockGateway, OptQuote
from paper.guards import PaperGuardError, assert_paper_accounts, assert_paper_port
from paper.runner import execute, plan_cycle
from trading.config import TradingConfig

CFG = TradingConfig(strategy="mm_passive", max_net_vega=1500.0, max_gross_vega=1500.0, mm_clip_frac=0.2, mm_ref_obs=20)
NOW = pd.Timestamp("2026-12-02 10:30")


def _bp(last_scale=0.8, n=300, end="2026-12-01"):
    idx = pd.bdate_range(end=end, periods=n)
    sc = [0.8] * (n - 1) + [last_scale]
    return pd.DataFrame({"loc": -3.0, "scale": sc, "df": 20.0, "iv": 0.2, "y": np.nan}, index=idx)


def _gw(held=None, shares=0, bid=15.00, ask=15.20):
    exp = pd.Timestamp("2027-01-12")
    return MockGateway(spot_px=700.0, quote=OptQuote(exp, 700.0, bid, ask, 41), held=held or [], shares=shares)


def test_guards_refuse_live_ports_and_non_paper_accounts():
    assert_paper_port(7497); assert_paper_port(4002)
    for p in (7496, 4001, 1234):
        with pytest.raises(PaperGuardError):
            assert_paper_port(p)
    assert assert_paper_accounts(["DU123456"]) == "DU123456"
    for bad in ([], ["U1234567"], ["DU123", "U999"]):
        with pytest.raises(PaperGuardError):
            assert_paper_accounts(bad)


def test_calm_forecast_posts_both_sides_never_crossing_the_market():
    plan = plan_cycle(_gw(), _bp(0.8), CFG, 0.04, 0.01, now=NOW)
    sides = {o["side"] for o in plan["orders"]}
    assert sides == {1, -1}
    for o in plan["orders"]:
        assert 0 < o["qty"] <= 5
        if o["side"] > 0:
            assert o["price"] <= 15.20 - 0.01 and o["price"] >= 15.00 - 1e-9
        else:
            assert o["price"] >= 15.00 + 0.01 and o["price"] <= 15.20 + 1e-9


def test_high_uncertainty_pulls_the_quotes():
    plan = plan_cycle(_gw(), _bp(1.5), CFG, 0.04, 0.01, now=NOW)
    assert plan["orders"] == [] and any("outside market" in n for n in plan["notes"])


def test_stale_forecast_does_not_quote():
    plan = plan_cycle(_gw(), _bp(0.8, end="2026-11-10"), CFG, 0.04, 0.01, now=NOW)
    assert plan["orders"] == [] and any("old" in n for n in plan["notes"])


def test_long_inventory_is_hedged_with_short_shares_and_skews_quotes_down():
    held = [dict(expiry=pd.Timestamp("2027-01-12"), strike=700.0, qty=3)]
    flat = plan_cycle(_gw(), _bp(0.8), CFG, 0.04, 0.01, now=NOW)
    lng = plan_cycle(_gw(held=held), _bp(0.8), CFG, 0.04, 0.01, now=NOW)
    assert lng["hedge"] < 0
    assert lng["mm"]["center_vol"] < flat["mm"]["center_vol"]
    assert abs(lng["net_delta_opt"]) > 100


def test_dry_run_sends_nothing_and_live_sends_to_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gw = _gw()
    plan = plan_cycle(gw, _bp(0.8), CFG, 0.04, 0.01, now=NOW)
    assert execute(gw, plan, live=False) == ["dry-run: nothing sent"] and gw.orders == []
    taken = execute(gw, plan, live=True)
    assert len([o for o in gw.orders if o["kind"] == "opt"]) == len(plan["orders"]) and taken


def test_stop_file_blocks_orders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "STOP").write_text("x")
    gw = _gw()
    plan = plan_cycle(gw, _bp(0.8), CFG, 0.04, 0.01, now=NOW)
    assert "STOP" in execute(gw, plan, live=True)[0] and gw.orders == []
