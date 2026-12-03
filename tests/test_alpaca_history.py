from datetime import date, timedelta

import pandas as pd
import pytest

from trading.alpaca_history import (
    AlpacaHistoryClient,
    download_intraday_history,
    latest_completed_weekday,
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


def test_bar_requests_reject_same_day_and_future_dates():
    session = _Session([])
    client = AlpacaHistoryClient("key", "secret", session=session)
    latest = latest_completed_weekday()
    requested_end = latest + timedelta(days=1)

    with pytest.raises(ValueError, match="latest completed weekday"):
        client.stock_bars("SPY", latest, requested_end)
    with pytest.raises(ValueError, match="latest completed weekday"):
        client.option_bars(["SPY250221C00100000"], latest, requested_end)

    assert session.requests == []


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


def test_downloader_rejects_same_day_and_future_end_before_requests(monkeypatch, tmp_path):
    class _Client:
        def stock_bars(self, *args, **kwargs):
            pytest.fail("No Alpaca request should be made for a same-day end date.")

    latest = date(2026, 12, 2)
    monkeypatch.setattr(
        "trading.alpaca_history.latest_completed_weekday",
        lambda: latest,
    )

    with pytest.raises(ValueError, match="latest completed weekday"):
        download_intraday_history(
            _Client(),
            date(2026, 12, 1),
            date(2026, 12, 3),
            output_dir=tmp_path,
        )
