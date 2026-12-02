import pytest
from config import RAW_DIR
from core.data_loader import load_market, load_option_panel, read_bloomberg_xlsx

pytestmark = pytest.mark.skipif(not (RAW_DIR / "SPY_data.xlsx").exists(), reason="raw data not present")


def test_spy_serial_dates_repaired_and_sorted():
    meta, df = read_bloomberg_xlsx(RAW_DIR / "SPY_data.xlsx")
    assert meta["n_serial_dates_repaired"] == 6
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert df.index.min().year == 2015


def test_market_frame():
    mkt, _ = load_market()
    assert mkt["close"].notna().all() and mkt["vix"].notna().all() and mkt["rate"].notna().all()
    assert 0.0 <= mkt["div_yield"].min() and mkt["div_yield"].max() <= 0.05
    # decimals, not percent
    assert mkt["iv_spy"].dropna().between(0.03, 1.5).all()


def test_option_panel():
    mkt, _ = load_market()
    p = load_option_panel(mkt=mkt)
    assert p["ticker"].nunique() == 8 and set(p["cp"]) == {"C", "P"}
    assert (p["bid"] <= p["ask"]).all()