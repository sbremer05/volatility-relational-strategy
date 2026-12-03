import json
from datetime import date

import pandas as pd

from run_intraday import _default_date_range, _save_result
from trading.alpaca_history import latest_completed_weekday
from trading.config import TradingConfig


def test_default_range_reuses_recent_complete_six_month_cache(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"start": "2026-06-02", "end": "2026-12-02"}),
        encoding="utf-8",
    )

    assert _default_date_range(tmp_path, date(2026, 12, 3)) == (
        date(2026, 6, 2),
        date(2026, 12, 2),
    )


def test_default_range_without_cache_ends_on_previous_weekday(tmp_path):
    assert _default_date_range(tmp_path, date(2026, 12, 7)) == (
        date(2026, 6, 4),
        date(2026, 12, 4),
    )


def test_latest_completed_weekday_skips_weekends():
    assert latest_completed_weekday(date(2026, 12, 7)) == date(2026, 12, 4)


def test_save_result_writes_fills_and_book_assumptions(tmp_path):
    result = {
        "daily": pd.DataFrame({"day_pnl": [1.0]}),
        "trades": pd.DataFrame({"symbol": ["SPY"]}),
        "signals": pd.DataFrame({"signal": [0]}),
        "fills": pd.DataFrame({"source": ["resting_cross"]}),
        "summary": {"n_fills": 1},
    }

    run_dir = _save_result(
        result,
        "market_maker",
        TradingConfig(strategy="market_maker", start="2025-01-01", end="2025-01-02"),
        tmp_path,
        {},
    )

    assert pd.read_csv(run_dir / "fills.csv")["source"].tolist() == ["resting_cross"]
    assumptions = json.loads((run_dir / "summary.json").read_text())["execution_assumptions"]
    assert "persist across minutes" in assumptions["market_making_book"]
    assert "mm_touch_fill_prob" in assumptions["resting_quote_fill"]
