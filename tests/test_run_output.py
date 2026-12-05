import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forecasting.spec import ContextSpec
from forecasting import context_sweep
from forecasting.feature_engineering import FeatureSet
from forecasting.run_output import create_run_dir, write_run_details
from forecasting.visualization import calibration, forecast_vs_actual
from main import _export_trading_forecast


def test_example_sweep_config_only_passes_context_fields_as_base():
    config_path = (
        Path(__file__).resolve().parents[1] / "config" / "sweep_example.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["holdout_start"] == "2024-01-01"
    ContextSpec().with_(**config["base"])


def test_forecast_export_writes_the_trading_input_csv(tmp_path):
    forecasts = pd.DataFrame(
        {
            "loc": [-3.0, -3.1],
            "scale": [0.2, 0.25],
            "df": [10.0, 10.0],
            "y": [-3.2, -2.9],
            "iv": [0.2, 0.21],
        },
        index=pd.date_range("2024-01-01", periods=2, name="date"),
    )

    path = _export_trading_forecast(forecasts, 21, output_dir=tmp_path)
    restored = pd.read_csv(path, index_col="date", parse_dates=True)

    assert path == tmp_path / "bayes_forecasts_h21.csv"
    pd.testing.assert_frame_equal(restored, forecasts, check_freq=False)


def test_run_directories_are_unique_and_details_are_json(tmp_path):
    first = create_run_dir("trial / one", root = tmp_path)
    second = create_run_dir("trial / one", root = tmp_path)
    details_path = write_run_details(first, {"spec": ContextSpec().to_dict()})

    assert first != second
    assert first.parent == second.parent == tmp_path
    assert "trial_one" in first.name
    assert json.loads(details_path.read_text())["spec"]["horizon"] == 21


def test_sweep_saves_each_trial_outputs_and_details(tmp_path, monkeypatch):
    dates = pd.date_range("2020-01-01", periods = 40)
    mkt = pd.DataFrame(index = dates)

    def fake_build_features(market, spec):
        return FeatureSet(
            X = pd.DataFrame(index = dates),
            ctx = pd.DataFrame(index = dates),
            y = pd.Series(np.linspace(-4, -2, len(dates)), index = dates),
            iv = pd.Series(0.2, index = dates),
            fwd_vol = pd.Series(0.2, index = dates),
            spec = spec,
        )

    def fake_walk_forward(features):
        return pd.DataFrame(
            {
                "loc": -3.0,
                "scale": 0.2,
                "df": 10.0,
                "y": np.linspace(-4, -2, len(dates)),
                "iv": 0.2,
            },
            index = dates,
        )

    monkeypatch.setattr(context_sweep, "build_features", fake_build_features)
    monkeypatch.setattr(context_sweep, "walk_forward_bayes", fake_walk_forward)
    monkeypatch.setattr(
        context_sweep,
        "implied",
        lambda market, spec: pd.Series(np.exp(-3.0), index = dates),
    )
    specs = [
        ContextSpec(name = "window_100", horizon = 5, train_window = 100),
        ContextSpec(name = "window_200", horizon = 10, train_window = 200),
    ]

    results = context_sweep.run_sweep(mkt, specs, output_dir = tmp_path)

    trials = sorted(tmp_path.glob("trial_*"))
    assert len(results) == len(trials) == 2
    for trial in trials:
        assert (trial / "bayes_forecasts.csv").exists()
        assert (trial / "trial_metrics.csv").exists()
        details = json.loads((trial / "run_details.json").read_text())
        assert details["status"] == "completed"
        assert details["forecast_count"] == 40


def test_forecast_plots_save_to_the_run_folder(tmp_path):
    forecasts = pd.DataFrame(
        {
            "loc": [-3.0, -3.1],
            "scale": [0.2, 0.25],
            "df": [10.0, 10.0],
            "y": [-3.2, -2.9],
            "iv": [0.2, 0.21],
        },
        index = pd.date_range("2024-01-01", periods = 2),
    )
    figures_dir = tmp_path / "figures"

    forecast_path = forecast_vs_actual(forecasts, output_dir = figures_dir)
    calibration_path = calibration(forecasts, output_dir = figures_dir)

    assert forecast_path.parent == calibration_path.parent == figures_dir
    assert forecast_path.exists() and calibration_path.exists()
