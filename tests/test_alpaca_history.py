from datetime import date, datetime, timezone

import pandas as pd
import pytest

from trading.alpaca_history import (
    AlpacaHistoryClient,
    AlpacaHistoryError,
    _utc_end_bound,
    download_intraday_history,
    select_daily_calls,
)


class _Response:
    ok = True
    status_code = 200
    reason = "OK"

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class _Session:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.requests = []

    def get(self, url, *, params, headers, timeout):
        self.requests.append((url, params))
        return _Response(self.payloads.pop(0))


def _bar(timestamp, price):
    return {
        "t": timestamp,
        "o": price,
        "h": price + 0.1,
        "l": price - 0.1,
        "c": price,
        "v": 10,
        "n": 2,
    }


def test_current_day_end_bound_stops_at_fifteen_minute_delay():
    now = datetime(2026, 12, 3, 14, 59, tzinfo=timezone.utc)

    assert _utc_end_bound(date(2026, 12, 3), now) == "2026-12-03T14:44:00Z"


def test_end_bound_rejects_future_dates():
    now = datetime(2026, 12, 3, 14, 59, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match="cannot be in the future"):
        _utc_end_bound(date(2026, 12, 4), now)


def test_option_bar_http_error_includes_endpoint_and_api_message():
    class _ForbiddenResponse(_Response):
        ok = False
        status_code = 403
        reason = "Forbidden"

        def __init__(self):
            super().__init__({"message": "OPRA agreement is not signed"})

    class _ForbiddenSession:
        def get(self, *args, **kwargs):
            return _ForbiddenResponse()

    client = AlpacaHistoryClient("key", "secret", session=_ForbiddenSession())

    with pytest.raises(
        AlpacaHistoryError,
        match=r"/v1beta1/options/bars \(403\): OPRA agreement is not signed",
    ):
        client.option_bars(
            ["SPY250221C00100000"], date(2025, 1, 2), date(2025, 1, 2)
        )


def test_stock_bar_pages_flatten_symbol_mapping_and_use_inclusive_dates():
    session = _Session(
        [
            {
                "bars": {"SPY": [_bar("2025-01-02T14:30:00Z", 100.0)]},
                "next_page_token": "second",
            },
            {"bars": {"SPY": [_bar("2025-01-02T14:31:00Z", 100.1)]}},
        ]
    )
    client = AlpacaHistoryClient("key", "secret", session=session)

    bars = client.stock_bars("SPY", date(2025, 1, 2), date(2025, 1, 2))

    assert bars["symbol"].tolist() == ["SPY", "SPY"]
    assert bars["close"].tolist() == [100.0, 100.1]
    assert session.requests[0][1]["start"] == "2025-01-02T00:00:00Z"
    assert session.requests[0][1]["end"] == "2025-01-03T00:00:00Z"
    assert session.requests[1][1]["page_token"] == "second"


def test_option_bar_pages_flatten_option_symbol_mapping():
    session = _Session(
        [
            {
                "bars": {
                    "SPY250221C00100000": [_bar("2025-01-02T14:30:00Z", 5.0)]
                }
            }
        ]
    )
    client = AlpacaHistoryClient("key", "secret", session=session)

    bars = client.option_bars(
        ["SPY250221C00100000"], date(2025, 1, 2), date(2025, 1, 2)
    )

    assert bars.loc[0, "symbol"] == "SPY250221C00100000"
    assert "feed" not in session.requests[0][1]


def test_daily_contract_selection_uses_first_regular_session_bar():
    stock = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-01-02T13:00:00Z", "2025-01-02T14:30:00Z"], utc=True
            ),
            "open": [90.0, 104.0],
        }
    )
    contracts = pd.DataFrame(
        {
            "symbol": ["SPY250221C00100000", "SPY250221C00105000"],
            "expiration_date": pd.to_datetime(["2025-02-21", "2025-02-21"]),
            "strike_price": [100.0, 105.0],
            "multiplier": ["100", "100"],
        }
    )

    selected = select_daily_calls(stock, contracts)

    assert len(selected) == 1
    assert selected.iloc[0]["symbol"] == "SPY250221C00105000"


def test_downloader_writes_manifest_and_bar_files(tmp_path):
    class _Client:
        def stock_bars(self, symbol, start, end, *, feed):
            return pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(["2025-01-02T14:30:00Z"], utc=True),
                    "symbol": [symbol],
                    "open": [100.0],
                    "high": [100.1],
                    "low": [99.9],
                    "close": [100.0],
                    "volume": [1000],
                    "trade_count": [10],
                }
            )

        def option_contracts(self, underlying, expiration_start, expiration_end, strike_min, strike_max):
            return pd.DataFrame(
                {
                    "symbol": ["SPY250221C00100000"],
                    "expiration_date": pd.to_datetime(["2025-02-21"]),
                    "strike_price": [100.0],
                    "multiplier": [100],
                    "status": ["active"],
                }
            )

        def option_bars(self, symbols, start, end):
            return pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(["2025-01-02T14:30:00Z"], utc=True),
                    "symbol": [symbols[0]],
                    "open": [5.0],
                    "high": [5.1],
                    "low": [4.9],
                    "close": [5.0],
                    "volume": [10],
                    "trade_count": [2],
                }
            )

    manifest = download_intraday_history(
        _Client(),
        date(2025, 1, 2),
        date(2025, 1, 2),
        output_dir=tmp_path,
    )

    assert manifest["selected_session_count"] == 1
    assert manifest["option_bar_count"] == 1
    assert manifest["options_feed"] == "indicative"
    assert (tmp_path / "spy_1min.csv").exists()
    assert (tmp_path / "spy_options_1min.csv").exists()
    assert (tmp_path / "selected_calls_by_session.csv").exists()
    assert (tmp_path / "manifest.json").exists()
