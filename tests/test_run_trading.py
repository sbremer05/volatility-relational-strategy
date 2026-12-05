import json
from types import SimpleNamespace

import pandas as pd

from trading.config import TradingConfig
from run_trading import _scenario_plan, _width_override, save
from trading.run_output import write_comparison_outputs


def test_daily_width_comparison_runs_baselines_once_and_both_market_makers():
    scenarios = _scenario_plan(True, "prob", [0.1, 0.5])

    assert scenarios == [
        ("prob", None, "prob"),
        ("point", None, "point"),
        ("always_short", None, "always_short"),
        ("always_long", None, "always_long"),
        ("market_maker", 0.1, "market_maker_width_0p1"),
        ("mm_passive", 0.1, "mm_passive_width_0p1"),
        ("market_maker", 0.5, "market_maker_width_0p5"),
        ("mm_passive", 0.5, "mm_passive_width_0p5"),
    ]


def test_daily_width_values_map_to_each_strategy_control():
    assert _width_override("market_maker", 0.5) == {
        "uncertainty_multiplier": 0.5
    }
    assert _width_override("mm_passive", 0.5) == {"mm_width_gamma": 0.5}
    assert _width_override("prob", None) == {}


def test_scenario_outputs_are_saved_under_the_timestamped_run(tmp_path):
    result = SimpleNamespace(
        daily=pd.DataFrame({"equity": [100.0], "day_pnl": [0.0]}),
        trades=pd.DataFrame({"pnl_est": [1.0]}),
        signals=pd.DataFrame({"signal": [1]}),
        label="synthetic",
        cfg=TradingConfig(strategy="prob"),
        summary={"total_pnl": 1.0},
    )
    run_dir = tmp_path / "20261205T120000Z_synthetic_daily_trading"
    run_dir.mkdir()

    scenario_dir = save(result, run_dir / "prob")

    assert scenario_dir == run_dir / "prob"
    assert {path.name for path in scenario_dir.iterdir()} == {
        "daily.csv",
        "trades.csv",
        "signals.csv",
        "summary.json",
    }
    summary = json.loads((scenario_dir / "summary.json").read_text())
    assert summary["config"]["strategy"] == "prob"


def test_daily_comparison_writes_csvs_and_cumulative_pnl_plot(tmp_path):
    daily = pd.DataFrame(
        {"day_pnl": [10.0, -4.0], "equity": [100010.0, 100006.0]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )

    comparison_dir = write_comparison_outputs(
        [{"scenario": "prob", "total_pnl": 6.0}],
        [("prob", daily)],
        tmp_path,
    )

    assert comparison_dir == tmp_path / "comparison"
    assert pd.read_csv(comparison_dir / "comparison.csv")["total_pnl"].tolist() == [
        6.0
    ]
    daily_pnl = pd.read_csv(comparison_dir / "daily_pnl.csv")
    assert daily_pnl["cumulative_pnl"].tolist() == [10.0, 6.0]
    assert (comparison_dir / "cumulative_pnl.png").stat().st_size > 0
