import json
from datetime import date

import pandas as pd

from run_intraday import (
    _default_date_range,
    _exercise_scenarios,
    _progress_reporter,
    _save_result,
    _scenario_plan,
)
from trading.alpaca_history import latest_completed_weekday
from trading.config import TradingConfig
from trading.run_output import (
    create_run_dir,
    scenario_output_dir,
    write_comparison_outputs,
)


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


def test_timestamped_run_folder_contains_scenario_outputs(tmp_path):
    run_dir = create_run_dir(tmp_path)

    assert run_dir.parent == tmp_path
    assert len(run_dir.name) == 22
    assert run_dir.is_dir()
    scenario_dir = _save_result(
        {
            "daily": pd.DataFrame({"day_pnl": [1.0]}),
            "trades": pd.DataFrame({"symbol": ["SPY"]}),
            "signals": pd.DataFrame({"signal": [0]}),
            "summary": {},
        },
        "prob",
        TradingConfig(start="2025-01-01", end="2025-01-02"),
        run_dir,
        {},
    )
    assert scenario_dir.parent == run_dir
    assert scenario_dir == scenario_output_dir(
        run_dir, "prob", "2025-01-01", "2025-01-02"
    )
    assert (scenario_dir / "daily.csv").exists()
    assert create_run_dir(tmp_path) != run_dir


def test_compare_widths_runs_directional_baselines_and_both_market_makers():
    scenarios = _scenario_plan(False, "prob", [0.1, 0.5])

    assert [scenario[0] for scenario in scenarios] == [
        "prob",
        "point",
        "always_short",
        "always_long",
        "market_maker",
        "mm_passive",
        "market_maker",
        "mm_passive",
    ]
    assert [scenario[1] for scenario in scenarios[4:]] == [0.1, 0.1, 0.5, 0.5]


def test_exercise_style_comparison_expands_each_width_scenario():
    scenarios = _scenario_plan(False, "market_maker", [0.1, 0.5])

    expanded = _exercise_scenarios(scenarios, "american", True)

    assert len(expanded) == 16
    assert (
        "market_maker",
        0.1,
        "market_maker_width_0p1",
        "american",
    ) in expanded
    assert (
        "market_maker",
        0.1,
        "market_maker_width_0p1",
        "european",
    ) in expanded


def test_progress_reporter_shows_completed_bars_and_remaining_time(capsys):
    progress = _progress_reporter("prob_american", 1, 2, [])

    progress(0, 100)
    progress(100, 100)

    output = capsys.readouterr().out
    assert "0/100 bars" in output
    assert "100% 100/100 bars" in output
    assert "left 0:00:00" in output


def test_write_comparison_persists_metrics_daily_pnl_and_plot(tmp_path):
    daily = pd.DataFrame(
        {"day_pnl": [10.0, -4.0], "equity": [100010.0, 100006.0]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )

    output = write_comparison_outputs(
        [{"scenario": "market_maker_width_0p5", "total_pnl": 6.0}],
        [("market_maker_width_0p5", daily)],
        tmp_path / "20261205_112511_123456",
    )

    assert output == tmp_path / "20261205_112511_123456" / "comparison"
    assert pd.read_csv(output / "comparison.csv")["total_pnl"].tolist() == [6.0]
    saved_daily = pd.read_csv(output / "daily_pnl.csv")
    assert saved_daily["cumulative_pnl"].tolist() == [10.0, 6.0]
    assert (output / "cumulative_pnl.png").stat().st_size > 0
