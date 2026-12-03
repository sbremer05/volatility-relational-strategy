import json
from datetime import date

from run_intraday import _default_date_range
from trading.alpaca_history import latest_completed_weekday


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
