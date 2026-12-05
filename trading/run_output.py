"""Shared output helpers for daily and intraday trading simulations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def create_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_root / timestamp
    suffix = 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            run_dir = output_root / f"{timestamp}_{suffix}"
            suffix += 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_run_details(run_dir: Path, details: dict) -> Path:
    path = run_dir / "run_details.json"
    path.write_text(
        json.dumps(details, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def scenario_output_dir(
    run_dir: Path,
    label: str,
    start: str | None,
    end: str | None,
) -> Path:
    if start is None or end is None:
        return run_dir / label
    return run_dir / f"{label}_{start}_{end}"


def save_scenario_outputs(
    output_dir: Path,
    *,
    config: dict,
    summary: dict,
    daily: pd.DataFrame,
    trades: pd.DataFrame,
    signals: pd.DataFrame,
    fills: pd.DataFrame | None = None,
    metadata: dict | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    daily.to_csv(output_dir / "daily.csv")
    trades.to_csv(output_dir / "trades.csv", index=False)
    signals.to_csv(output_dir / "signals.csv", index=False)
    if fills is not None:
        fills.to_csv(output_dir / "fills.csv", index=False)

    details = {"config": config, "summary": summary, **(metadata or {})}
    (output_dir / "summary.json").write_text(
        json.dumps(details, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return output_dir


def write_comparison_outputs(
    rows: list[dict],
    daily_curves: list[tuple[str, pd.DataFrame]],
    output_dir: Path,
) -> Path:
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(comparison_dir / "comparison.csv", index=False)

    daily_frames = []
    figure, axis = plt.subplots(figsize=(12, 6))
    for label, daily in daily_curves:
        if daily.empty:
            continue
        ordered = daily.sort_index()
        dates = pd.to_datetime(ordered.index)
        cumulative_pnl = ordered["day_pnl"].cumsum()
        axis.plot(dates, cumulative_pnl, label=label)
        daily_frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "scenario": label,
                    "daily_pnl": ordered["day_pnl"].to_numpy(),
                    "cumulative_pnl": cumulative_pnl.to_numpy(),
                    "equity": ordered["equity"].to_numpy(),
                }
            )
        )

    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set(title="Cumulative P&L by strategy", xlabel="Date", ylabel="P&L ($)")
    axis.grid(alpha=0.25)
    if daily_frames:
        axis.legend()
    figure.tight_layout()
    figure.savefig(comparison_dir / "cumulative_pnl.png", dpi=150)
    plt.close(figure)

    if daily_frames:
        pd.concat(daily_frames, ignore_index=True).to_csv(
            comparison_dir / "daily_pnl.csv", index=False
        )
    return comparison_dir
