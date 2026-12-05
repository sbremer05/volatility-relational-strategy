"""Download Alpaca minute history and run historical option-strategy simulations."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
import math
import shutil
from pathlib import Path
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import OUT_DIR, ROOT
from trading.alpaca_history import (
    DEFAULT_HISTORY_DIR,
    AlpacaHistoryClient,
    AlpacaHistoryError,
    download_intraday_history,
    latest_completed_weekday,
    load_alpaca_credentials,
)
from trading.config import TradingConfig
from trading.intraday_engine import MinuteBarEngine

FORECAST_DIR = OUT_DIR / "tables"
STRATEGIES = (
    "prob",
    "point",
    "market_maker",
    "mm_passive",
    "always_short",
    "always_long",
)
HISTORY_FILES = (
    "spy_1min.csv",
    "spy_call_contracts.csv",
    "selected_calls_by_session.csv",
    "spy_options_1min.csv",
    "manifest.json",
)


def _coerce(value: str):
    for converter in (int, float):
        try:
            return converter(value)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(value.lower(), value)


def _format_duration(seconds: float) -> str:
    return str(timedelta(seconds=max(0, round(seconds))))


def _create_run_dir(output_dir: Path, now: datetime | None = None) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _progress_reporter(
    label: str,
    scenario_number: int,
    scenario_count: int,
    completed_durations: list[float],
):
    started = monotonic()
    last_print = 0.0
    last_width = 0
    finished = False

    def report(completed_bars: int, total_bars: int):
        nonlocal last_print, last_width, finished
        now = monotonic()
        if (
            completed_bars not in (0, total_bars)
            and now - last_print < 1.0
        ):
            return

        elapsed = now - started
        fraction = completed_bars / total_bars if total_bars else 1.0
        if completed_bars == total_bars and not finished:
            completed_durations.append(elapsed)
            finished = True

        average_duration = (
            sum(completed_durations) / len(completed_durations)
            if completed_durations
            else None
        )
        if average_duration is None:
            remaining = "estimating"
        else:
            projected_duration = (
                elapsed / fraction
                if fraction >= 0.05
                else average_duration
            )
            eta_seconds = (
                max(0.0, projected_duration - elapsed)
                + average_duration * (scenario_count - scenario_number)
            )
            remaining = _format_duration(eta_seconds)

        prefix = f"[{scenario_number}/{scenario_count}] "
        suffix = (
            f" {fraction:.0%} {completed_bars:,}/{total_bars:,} bars | "
            f"elapsed {_format_duration(elapsed)} | left {remaining}"
        )
        columns = max(60, shutil.get_terminal_size(fallback=(100, 20)).columns)
        label_width = max(8, columns - len(prefix) - len(suffix) - 1)
        short_label = (
            label
            if len(label) <= label_width
            else f"{label[: label_width - 3]}..."
        )
        message = f"{prefix}{short_label}{suffix}"
        print(
            "\r" + message.ljust(last_width),
            end="\n" if completed_bars == total_bars else "",
            flush=True,
        )
        last_width = len(message)
        last_print = now

    return report


def _default_date_range(history_dir: Path, today: date | None = None) -> tuple[date, date]:
    end = latest_completed_weekday(today)

    manifest_path = history_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cached_start = date.fromisoformat(manifest["start"])
            cached_end = date.fromisoformat(manifest["end"])
            if cached_end <= end and (end - cached_end).days <= 4:
                start = (pd.Timestamp(cached_end) - pd.DateOffset(months=6)).date()
                if cached_start <= start:
                    return start, cached_end
        except (OSError, KeyError, ValueError):
            pass

    start = (pd.Timestamp(end) - pd.DateOffset(months=6)).date()
    return start, end


def _load_history(history_dir: Path, start: date, end: date):
    paths = {name: history_dir / name for name in HISTORY_FILES}
    if any(not path.exists() for path in paths.values()):
        raise FileNotFoundError("Intraday history files are incomplete.")
    manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
    if manifest["start"] > start.isoformat() or manifest["end"] < end.isoformat():
        raise ValueError("Cached Alpaca history does not cover the requested date range.")

    stocks = pd.read_csv(paths["spy_1min.csv"])
    options = pd.read_csv(paths["spy_options_1min.csv"])
    schedule = pd.read_csv(paths["selected_calls_by_session.csv"])
    stock_dates = pd.to_datetime(stocks["timestamp"], utc=True).dt.tz_convert(
        "America/New_York"
    ).dt.date
    option_dates = pd.to_datetime(options["timestamp"], utc=True).dt.tz_convert(
        "America/New_York"
    ).dt.date
    schedule_dates = pd.to_datetime(schedule["date"]).dt.date
    stocks = stocks.loc[(stock_dates >= start) & (stock_dates <= end)].copy()
    options = options.loc[(option_dates >= start) & (option_dates <= end)].copy()
    schedule = schedule.loc[(schedule_dates >= start) & (schedule_dates <= end)].copy()
    if stocks.empty or schedule.empty:
        raise ValueError("No cached minute data or selected contracts in the requested range.")
    return stocks, options, schedule, manifest


def _ensure_history(
    history_dir: Path,
    start: date,
    end: date,
    *,
    refresh: bool,
    stock_feed: str,
    target_dte: int,
    min_dte: int,
    max_dte: int,
):
    if not refresh:
        try:
            cached = _load_history(history_dir, start, end)
            manifest = cached[3]
            if (
                manifest.get("stock_feed") == stock_feed
                and manifest.get("target_dte") == target_dte
                and manifest.get("min_dte") == min_dte
                and manifest.get("max_dte") == max_dte
            ):
                return cached
            raise ValueError("Cached history settings do not match the request.")
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
            pass
    key_id, secret_key = load_alpaca_credentials()
    client = AlpacaHistoryClient(key_id, secret_key)
    manifest = download_intraday_history(
        client,
        start,
        end,
        stock_feed=stock_feed,
        target_dte=target_dte,
        min_dte=min_dte,
        max_dte=max_dte,
        output_dir=history_dir,
    )
    return _load_history(history_dir, start, end)[:3] + (manifest,)


def _load_daily_inputs(horizon: int):
    forecast_path = FORECAST_DIR / f"bayes_forecasts_h{horizon}.csv"
    market_path = ROOT / "data" / "processed" / "market_daily.csv"
    if not forecast_path.exists():
        raise FileNotFoundError(
            f"Missing {forecast_path}. Run: python main.py forecast --horizon {horizon}"
        )
    if not market_path.exists():
        raise FileNotFoundError(f"Missing daily market inputs: {market_path}")
    forecasts = pd.read_csv(forecast_path, index_col=0, parse_dates=True)
    market = pd.read_csv(market_path, index_col=0, parse_dates=True)
    return forecasts, market


def _save_result(
    result,
    strategy: str,
    cfg: TradingConfig,
    output_dir: Path,
    manifest,
    *,
    run_label: str | None = None,
):
    run_dir = output_dir / f"{run_label or strategy}_{cfg.start}_{cfg.end}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result["daily"].to_csv(run_dir / "daily.csv")
    result["trades"].to_csv(run_dir / "trades.csv", index=False)
    result["signals"].to_csv(run_dir / "signals.csv", index=False)
    if "fills" in result:
        result["fills"].to_csv(run_dir / "fills.csv", index=False)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "config": cfg.to_dict(),
                "summary": result["summary"],
                "data": manifest,
                "performance_conventions": {
                    "annualization_days": 252,
                    "sharpe": "annualized from daily equity returns using sqrt(252), with a zero risk-free rate",
                    "ann_return": "geometric annualized return (CAGR) using 252 trading sessions per year",
                    "capital": "configured initial simulated equity; broker buying power and margin are not modeled",
                },
                "capital_utilization_conventions": {
                    "gross_exposure": "minute-level sum of absolute marked option values and absolute SPY hedge notional",
                    "long_position_value": "minute-level marked value of long options and long SPY shares; short positions are excluded",
                    "percentage": "measured against configured starting capital",
                    "max_and_average": "maximum and arithmetic average across minute bars; daily.csv reports the same statistics per session",
                    "limitation": "exposure and long-position value are not broker margin, buying power, or funds reserved for short positions",
                },
                "execution_assumptions": {
                    "signal_timing": "directional signals use completed minute bars; new orders cannot fill on the bar that generated them",
                    "option_price_source": "trade OHLC bars; not historical bid/ask quotes",
                    "option_valuation": (
                        "American CRR binomial tree with continuous dividend yield"
                        if cfg.exercise_style == "american"
                        else "European Black-Scholes with continuous dividend yield"
                    ),
                    "market_order_fill": "next eligible minute close plus/minus configured estimated half-spread",
                    "market_making_book": "quotes persist across minutes; price/size changes beyond configured tolerances cancel and replace",
                    "resting_quote_fill": "a later bar trades through the limit; touches use mm_touch_fill_prob; gap-through fills use the bar open",
                    "marketable_when_sent": "immediate fills use the estimated data bid/ask; mm_passive is post-only",
                    "fill_size": "max(1, floor(bar volume * mm_participation)) contracts, shared in order time priority",
                    "not_modeled": "queue position, hidden liquidity, market impact, and buying power/margin",
                    "delta_hedging": "SPY shares rebalance on a later minute using the configured cost assumption",
                },
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir


def _format_width(value: float) -> str:
    return format(value, ".12g").replace("-", "m").replace(".", "p")


def _scenario_plan(compare: bool, strategy: str, compare_widths: list[float] | None):
    market_makers = ("market_maker", "mm_passive")
    if compare_widths is not None:
        scenarios = [
            (name, None, name)
            for name in STRATEGIES
            if name not in market_makers
        ]
        scenarios.extend(
            (name, width, f"{name}_width_{_format_width(width)}")
            for width in compare_widths
            for name in market_makers
        )
        return scenarios
    names = STRATEGIES if compare else (strategy,)
    return [(name, None, name) for name in names]


def _exercise_scenarios(
    scenarios: list[tuple[str, float | None, str]],
    exercise_style: str,
    compare_styles: bool,
) -> list[tuple[str, float | None, str, str]]:
    styles = ("american", "european") if compare_styles else (exercise_style,)
    return [
        (*scenario, style)
        for scenario in scenarios
        for style in styles
    ]


def _write_comparison(
    rows: list[dict],
    daily_curves: list[tuple[str, pd.DataFrame]],
    output_dir: Path,
) -> Path:
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(comparison_dir / "comparison.csv", index=False)
    daily_frames = []
    figure, axis = plt.subplots(figsize=(12, 6))
    for label, daily in daily_curves:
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
    if daily_curves:
        axis.legend()
    figure.tight_layout()
    figure.savefig(comparison_dir / "cumulative_pnl.png", dpi=150)
    plt.close(figure)

    if daily_frames:
        pd.concat(daily_frames, ignore_index=True).to_csv(
            comparison_dir / "daily_pnl.csv", index=False
        )
    return comparison_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--strategy", choices=STRATEGIES, default="prob")
    parser.add_argument("--compare", action="store_true", help="Run all six strategies.")
    parser.add_argument(
        "--exercise-style",
        choices=("american", "european"),
        default="american",
        help="Option valuation and Greeks; SPY options are American.",
    )
    parser.add_argument(
        "--compare-exercise-styles",
        action="store_true",
        help="Run each planned scenario with both American and European pricing.",
    )
    parser.add_argument(
        "--compare-widths",
        type=float,
        nargs="+",
        metavar="MULTIPLIER",
        help="Compare all strategies, running both market makers at each mm_uncertainty_multiplier.",
    )
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--stock-feed", choices=("iex", "sip"), default="iex")
    parser.add_argument("--target-dte", type=int, default=45)
    parser.add_argument("--min-dte", type=int, default=20)
    parser.add_argument("--max-dte", type=int, default=60)
    parser.add_argument("--option-half-spread-bps", type=float, default=25.0)
    parser.add_argument("--max-option-stale-minutes", type=int, default=5)
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT_DIR / "intraday_runs",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    default_start, default_end = _default_date_range(args.history_dir)
    args.end = args.end or default_end
    args.start = args.start or (
        (pd.Timestamp(args.end) - pd.DateOffset(months=6)).date()
        if args.end != default_end
        else default_start
    )
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    latest_date = latest_completed_weekday()
    if args.end > latest_date:
        parser.error(f"--end must be on or before {latest_date.isoformat()}")
    if not args.min_dte <= args.target_dte <= args.max_dte:
        parser.error("DTE values must satisfy min-dte <= target-dte <= max-dte")
    if args.compare_widths is not None and (
        any(not math.isfinite(width) or width < 0 for width in args.compare_widths)
        or len(set(args.compare_widths)) != len(args.compare_widths)
    ):
        parser.error("--compare-widths values must be unique, finite, and non-negative")
    try:
        stocks, options, schedule, manifest = _ensure_history(
            args.history_dir,
            args.start,
            args.end,
            refresh=args.refresh_data,
            stock_feed=args.stock_feed,
            target_dte=args.target_dte,
            min_dte=args.min_dte,
            max_dte=args.max_dte,
        )
    except AlpacaHistoryError as exc:
        parser.error(str(exc))
    if args.download_only:
        print(json.dumps(manifest, indent=2))
        return

    forecasts, market = _load_daily_inputs(args.horizon)
    overrides = {}
    for item in args.set:
        if "=" not in item:
            parser.error("--set values must be KEY=VALUE")
        key, value = item.split("=", 1)
        if key in {"strategy", "horizon", "start", "end", "exercise_style"}:
            parser.error(f"Use the dedicated CLI option instead of --set {key}=...")
        if key not in TradingConfig.__dataclass_fields__:
            parser.error(f"Unknown TradingConfig setting: {key}")
        overrides[key] = _coerce(value)

    scenarios = _exercise_scenarios(
        _scenario_plan(args.compare, args.strategy, args.compare_widths),
        args.exercise_style,
        args.compare_exercise_styles,
    )
    run_dir = _create_run_dir(args.output_dir)
    rows = []
    daily_curves = []
    completed_durations = []
    for scenario_number, (strategy, width, label, exercise_style) in enumerate(
        scenarios, start=1
    ):
        scenario_label = (
            label
            if label.endswith(f"_{exercise_style}")
            else f"{label}_{exercise_style}"
        )
        scenario_overrides = dict(overrides)
        if width is not None:
            scenario_overrides["mm_uncertainty_multiplier"] = width
        cfg = TradingConfig(
            strategy=strategy,
            horizon=args.horizon,
            start=args.start.isoformat(),
            end=args.end.isoformat(),
            exercise_style=exercise_style,
            **scenario_overrides,
        )
        progress_callback = _progress_reporter(
            scenario_label,
            scenario_number,
            len(scenarios),
            completed_durations,
        )
        result = MinuteBarEngine(
            cfg,
            forecasts,
            market,
            stocks,
            options,
            schedule,
            option_half_spread_bps=args.option_half_spread_bps,
            max_option_stale_minutes=args.max_option_stale_minutes,
        ).run(progress_callback=progress_callback)
        run_dir = _save_result(
            result,
            strategy,
            cfg,
            run_dir,
            manifest,
            run_label=scenario_label,
        )
        summary = result["summary"]
        rows.append(
            {
                "scenario": scenario_label,
                "strategy": strategy,
                "exercise_style": exercise_style,
                "mm_uncertainty_multiplier": (
                    cfg.mm_uncertainty_multiplier
                    if strategy in ("market_maker", "mm_passive")
                    else None
                ),
                "configured_starting_capital": cfg.capital,
                "broker_margin_required": None,
                "capital_requirement_note": "Broker buying power and margin are not modeled.",
                **summary,
                "total_return_pct": 100.0 * summary.get("total_return", float("nan")),
                "annualized_return_pct": 100.0 * summary.get("ann_return", float("nan")),
                "annualized_sharpe": summary.get("sharpe"),
                "annualized_vol_pct": 100.0 * summary.get("ann_vol", float("nan")),
                "max_drawdown_pct": 100.0 * summary.get("max_drawdown", float("nan")),
                "output": str(run_dir),
            }
        )
        daily_curves.append((scenario_label, result["daily"].copy()))

    comparison_dir = _write_comparison(
        rows, daily_curves, run_dir
    )
    table_columns = [
        "strategy",
        "exercise_style",
        "mm_uncertainty_multiplier",
        "configured_starting_capital",
        "total_pnl",
        "total_return_pct",
        "annualized_return_pct",
        "annualized_sharpe",
        "max_drawdown_pct",
        "max_gross_exposure_pct",
        "avg_gross_exposure_pct",
        "max_long_position_value_pct",
        "avg_long_position_value_pct",
        "n_trades",
        "n_fills",
        "modeled_option_marks",
        "costs_total",
    ]
    print(pd.DataFrame(rows).set_index("scenario")[table_columns].round(3).to_string())
    print(f"\nComparison files: {comparison_dir}")


if __name__ == "__main__":
    main()
