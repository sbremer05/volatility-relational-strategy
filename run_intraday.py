"""Download Alpaca minute history and run historical option-strategy simulations."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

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


def _save_result(result, strategy: str, cfg: TradingConfig, output_dir: Path, manifest):
    run_dir = output_dir / f"{strategy}_{cfg.start}_{cfg.end}"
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
                "execution_assumptions": {
                    "signal_timing": "directional signals use completed minute bars; new orders cannot fill on the bar that generated them",
                    "option_price_source": "trade OHLC bars; not historical bid/ask quotes",
                    "market_order_fill": "next eligible minute close plus/minus configured estimated half-spread",
                    "market_making_book": "quotes persist across minutes; price/size changes beyond configured tolerances cancel and replace",
                    "resting_quote_fill": "a later bar trades through the limit; touches use mm_touch_fill_prob; gap-through fills use the bar open",
                    "marketable_when_sent": "immediate fills use the estimated data bid/ask; mm_passive is post-only",
                    "fill_size": "bar volume is capped by mm_participation, shared in order time priority",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--strategy", choices=STRATEGIES, default="prob")
    parser.add_argument("--compare", action="store_true", help="Run all six strategies.")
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
        if key in {"strategy", "horizon", "start", "end"}:
            parser.error(f"Use the dedicated CLI option instead of --set {key}=...")
        if key not in TradingConfig.__dataclass_fields__:
            parser.error(f"Unknown TradingConfig setting: {key}")
        overrides[key] = _coerce(value)

    strategies = STRATEGIES if args.compare else (args.strategy,)
    rows = []
    for strategy in strategies:
        cfg = TradingConfig(
            strategy=strategy,
            horizon=args.horizon,
            start=args.start.isoformat(),
            end=args.end.isoformat(),
            **overrides,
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
        ).run()
        run_dir = _save_result(result, strategy, cfg, args.output_dir, manifest)
        rows.append(
            {
                "strategy": strategy,
                **{
                    key: result["summary"].get(key)
                    for key in (
                        "total_pnl",
                        "sharpe",
                        "max_drawdown",
                        "n_trades",
                        "win_rate",
                        "costs_total",
                        "pnl_gamma",
                        "pnl_theta",
                        "pnl_vega",
                    )
                },
                "output": str(run_dir),
            }
        )
    print(pd.DataFrame(rows).set_index("strategy").round(3).to_string())


if __name__ == "__main__":
    main()
