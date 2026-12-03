"""Download Alpaca minute bars for historical SPY option-strategy backtests."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from config import ROOT

DATA_URL = "https://data.alpaca.markets"
PAPER_URL = "https://paper-api.alpaca.markets"
OPTIONS_HISTORY_START = pd.Timestamp("2024-02-01")
DEFAULT_HISTORY_DIR = ROOT / "data" / "alpaca_intraday"


class AlpacaHistoryError(RuntimeError):
    """Raised when Alpaca data cannot be retrieved or validated."""


def latest_completed_weekday(today: date | None = None) -> date:
    latest = (today or date.today()) - timedelta(days=1)
    while latest.weekday() >= 5:
        latest -= timedelta(days=1)
    return latest


def _validate_history_range(start: date, end: date) -> None:
    if start > end:
        raise ValueError("start must be on or before end")
    latest = latest_completed_weekday()
    if end > latest:
        raise ValueError(
            "Historical data requests must end on or before the latest completed "
            f"weekday ({latest.isoformat()}); same-day and future data are not requested."
        )


def _utc_midnight(day: date) -> str:
    return datetime.combine(day, time.min, tzinfo=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def load_alpaca_credentials() -> tuple[str, str]:
    load_dotenv(ROOT / ".env")
    key_id = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key_id or not secret_key:
        raise AlpacaHistoryError(
            "Set APCA_API_KEY_ID/APCA_API_SECRET_KEY or "
            "ALPACA_API_KEY/ALPACA_SECRET_KEY in the ignored .env file."
        )
    return key_id, secret_key


class AlpacaHistoryClient:
    """Small read-only client for minute bars and option contract metadata."""

    def __init__(
        self,
        key_id: str,
        secret_key: str,
        *,
        session: requests.Session | None = None,
        data_url: str = DATA_URL,
        paper_url: str = PAPER_URL,
    ):
        self.session = session or requests.Session()
        self.headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
        }
        self.data_url = data_url.rstrip("/")
        self.paper_url = paper_url.rstrip("/")

    def _pages(
        self,
        url: str,
        params: dict[str, Any],
        collection_key: str,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token = None
        while True:
            request_params = {**params, "limit": 10_000}
            if page_token:
                request_params["page_token"] = page_token
            try:
                response = self.session.get(
                    url, params=request_params, headers=self.headers, timeout=30
                )
            except requests.RequestException as exc:
                raise AlpacaHistoryError(f"Alpaca request failed: {exc}") from exc
            if not response.ok:
                detail = ""
                try:
                    payload = response.json()
                    detail = str(payload.get("message") or payload.get("error") or "")
                except ValueError:
                    detail = response.reason
                raise AlpacaHistoryError(
                    f"Alpaca request failed ({response.status_code})"
                    + (f": {detail}" if detail else "")
                )
            payload = response.json()
            collection = payload.get(collection_key, [])
            if isinstance(collection, dict):
                for symbol, bars in collection.items():
                    if isinstance(bars, list):
                        items.extend(dict(bar, symbol=symbol) for bar in bars)
            else:
                items.extend(collection)
            page_token = payload.get("next_page_token")
            if not page_token:
                return items

    def stock_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        feed: str = "iex",
    ) -> pd.DataFrame:
        _validate_history_range(start, end)
        rows = self._pages(
            f"{self.data_url}/v2/stocks/bars",
            {
                "symbols": symbol,
                "timeframe": "1Min",
                "start": _utc_midnight(start),
                "end": _utc_midnight(end + timedelta(days=1)),
                "sort": "asc",
                "feed": feed,
                "adjustment": "split",
            },
            "bars",
        )
        if not rows:
            return _empty_bars()
        return _normalize_bars(rows, symbol=symbol)

    def option_contracts(
        self,
        underlying: str,
        expiration_start: date,
        expiration_end: date,
        strike_min: float,
        strike_max: float,
    ) -> pd.DataFrame:
        contracts: list[dict[str, Any]] = []
        for status in ("active", "inactive"):
            contracts.extend(
                self._pages(
                    f"{self.paper_url}/v2/options/contracts",
                    {
                        "underlying_symbols": underlying,
                        "type": "call",
                        "status": status,
                        "expiration_date_gte": expiration_start.isoformat(),
                        "expiration_date_lte": expiration_end.isoformat(),
                        "strike_price_gte": strike_min,
                        "strike_price_lte": strike_max,
                    },
                    "option_contracts",
                )
            )
        if not contracts:
            return pd.DataFrame(
                columns=[
                    "symbol",
                    "expiration_date",
                    "strike_price",
                    "multiplier",
                    "status",
                ]
            )
        out = pd.DataFrame(contracts).drop_duplicates("symbol")
        out["expiration_date"] = pd.to_datetime(out["expiration_date"]).dt.normalize()
        out["strike_price"] = pd.to_numeric(out["strike_price"], errors="coerce")
        out["multiplier"] = pd.to_numeric(out["multiplier"], errors="coerce")
        return out

    def option_bars(
        self,
        symbols: list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        _validate_history_range(start, end)
        if not symbols:
            return _empty_bars()
        if len(symbols) > 100:
            raise ValueError("Alpaca accepts at most 100 option symbols per bars request.")
        rows = self._pages(
            f"{self.data_url}/v1beta1/options/bars",
            {
                "symbols": ",".join(symbols),
                "timeframe": "1Min",
                "start": _utc_midnight(start),
                "end": _utc_midnight(end + timedelta(days=1)),
                "sort": "asc",
            },
            "bars",
        )
        if not rows:
            return _empty_bars()
        return _normalize_bars(rows)


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["timestamp", "symbol", "open", "high", "low", "close", "volume", "trade_count"]
    )


def _normalize_bars(rows: list[dict[str, Any]], symbol: str | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(rows).rename(
        columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trade_count"}
    )
    if "symbol" not in frame:
        frame["symbol"] = symbol
    columns = ["timestamp", "symbol", "open", "high", "low", "close", "volume", "trade_count"]
    frame = frame.reindex(columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for column in ("open", "high", "low", "close", "volume", "trade_count"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def select_daily_calls(
    stock_bars: pd.DataFrame,
    contracts: pd.DataFrame,
    *,
    target_dte: int = 45,
    min_dte: int = 20,
    max_dte: int = 60,
) -> pd.DataFrame:
    """Select one ATM call per session using only that session's first SPY bar."""
    if stock_bars.empty or contracts.empty:
        return pd.DataFrame(columns=["date", "symbol", "expiration_date", "strike", "dte", "spot"])

    stock = stock_bars.copy()
    stock["timestamp"] = pd.to_datetime(stock["timestamp"], utc=True)
    stock["timestamp_et"] = stock["timestamp"].dt.tz_convert("America/New_York")
    stock["date"] = stock["timestamp_et"].dt.date
    stock = stock.sort_values("timestamp_et")
    session_time = stock["timestamp_et"].dt.time
    regular_hours = (
        (stock["timestamp_et"].dt.weekday < 5)
        & (session_time >= time(9, 30))
        & (session_time < time(16))
    )
    stock = stock.loc[regular_hours]
    contracts = contracts.copy()
    contracts["expiration_date"] = pd.to_datetime(
        contracts["expiration_date"]
    ).dt.normalize()
    contracts["strike_price"] = pd.to_numeric(
        contracts["strike_price"], errors="coerce"
    )
    contracts["multiplier"] = pd.to_numeric(
        contracts["multiplier"], errors="coerce"
    )
    contracts = contracts[
        (contracts["multiplier"] == 100)
        & contracts["symbol"].notna()
        & contracts["strike_price"].notna()
    ]

    selected = []
    for session_date, bars in stock.groupby("date", sort=True):
        spot = float(bars.iloc[0]["open"])
        day = pd.Timestamp(session_date)
        dte = (contracts["expiration_date"] - day).dt.days
        eligible = contracts[dte.between(min_dte, max_dte)].copy()
        if eligible.empty:
            continue
        eligible["dte"] = dte.loc[eligible.index]
        expiry = (
            eligible[["expiration_date", "dte"]]
            .drop_duplicates()
            .assign(target_distance=lambda frame: (frame["dte"] - target_dte).abs())
            .sort_values(["target_distance", "expiration_date"])
            .iloc[0]["expiration_date"]
        )
        same_expiry = eligible[eligible["expiration_date"] == expiry].copy()
        same_expiry["strike_distance"] = (same_expiry["strike_price"] - spot).abs()
        contract = same_expiry.sort_values(
            ["strike_distance", "strike_price"]
        ).iloc[0]
        selected.append(
            {
                "date": day,
                "symbol": str(contract["symbol"]),
                "expiration_date": pd.Timestamp(expiry),
                "strike": float(contract["strike_price"]),
                "dte": int(contract["dte"]),
                "spot": spot,
            }
        )
    return pd.DataFrame(selected)


def atomic_write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, default=str) + "\n"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def download_intraday_history(
    client: AlpacaHistoryClient,
    start: date,
    end: date,
    *,
    underlying: str = "SPY",
    stock_feed: str = "iex",
    target_dte: int = 45,
    min_dte: int = 20,
    max_dte: int = 60,
    output_dir: Path = DEFAULT_HISTORY_DIR,
) -> dict[str, Any]:
    _validate_history_range(start, end)
    if pd.Timestamp(start) < OPTIONS_HISTORY_START:
        raise ValueError(
            "Alpaca historical options data starts in February 2024; choose a later start date."
        )
    if stock_feed not in {"iex", "sip"}:
        raise ValueError("stock_feed must be 'iex' or 'sip'")

    stocks = client.stock_bars(underlying, start, end, feed=stock_feed)
    if stocks.empty:
        raise AlpacaHistoryError(
            f"No {underlying} minute bars returned for {start} through {end}."
        )

    lower_expiry = start + timedelta(days=min_dte)
    upper_expiry = end + timedelta(days=max_dte)
    contracts = client.option_contracts(
        underlying,
        lower_expiry,
        upper_expiry,
        float(stocks["low"].min()) * 0.9,
        float(stocks["high"].max()) * 1.1,
    )
    schedule = select_daily_calls(
        stocks,
        contracts,
        target_dte=target_dte,
        min_dte=min_dte,
        max_dte=max_dte,
    )
    if schedule.empty:
        raise AlpacaHistoryError(
            "No standard SPY call contracts matched the requested date and DTE range."
        )

    symbols = sorted(schedule["symbol"].unique().tolist())
    option_frames = []
    date_cursor = start
    while date_cursor <= end:
        date_end = min(date_cursor + timedelta(days=29), end)
        for offset in range(0, len(symbols), 25):
            option_frames.append(
                client.option_bars(
                    symbols[offset : offset + 25],
                    date_cursor,
                    date_end,
                )
            )
        date_cursor = date_end + timedelta(days=1)
    options = pd.concat(
        [frame for frame in option_frames if not frame.empty],
        ignore_index=True,
    ) if any(not frame.empty for frame in option_frames) else _empty_bars()
    if options.empty:
        raise AlpacaHistoryError(
            "Alpaca returned no option minute bars for the selected contracts and date range."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_frame(stocks, output_dir / "spy_1min.csv")
    atomic_write_frame(contracts, output_dir / "spy_call_contracts.csv")
    atomic_write_frame(schedule, output_dir / "selected_calls_by_session.csv")
    atomic_write_frame(options, output_dir / "spy_options_1min.csv")
    manifest = {
        "provider": "Alpaca Market Data",
        "underlying": underlying,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "timeframe": "1Min",
        "stock_feed": stock_feed,
        "target_dte": target_dte,
        "min_dte": min_dte,
        "max_dte": max_dte,
        "options_feed": "indicative",
        "option_price_source": "minute trade OHLC bars; not bid/ask quotes",
        "stock_bar_count": int(len(stocks)),
        "contract_count": int(len(contracts)),
        "selected_session_count": int(len(schedule)),
        "selected_contract_count": int(len(symbols)),
        "option_bar_count": int(len(options)),
    }
    atomic_write_json(manifest, output_dir / "manifest.json")
    return manifest
