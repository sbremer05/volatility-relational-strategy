import numpy as np
import pandas as pd
import pytest

from options.black_scholes import bs_price
from trading.config import TradingConfig
from trading.intraday_engine import MinuteBarEngine


def _intraday_fixture():
    timestamps = []
    for day in ("2025-01-02", "2025-01-03"):
        start = pd.Timestamp(f"{day} 09:30", tz="America/New_York")
        timestamps.extend(start + pd.Timedelta(minutes=i) for i in range(3))

    spots = [100.0, 100.2, 100.4, 100.5, 100.7, 100.8]
    expiry = pd.Timestamp("2025-02-14")
    stock_rows = []
    option_rows = []
    for timestamp, spot in zip(timestamps, spots):
        utc_timestamp = timestamp.tz_convert("UTC")
        stock_rows.append(
            {
                "timestamp": utc_timestamp,
                "symbol": "SPY",
                "open": spot,
                "high": spot + 0.05,
                "low": spot - 0.05,
                "close": spot,
                "volume": 1000,
                "trade_count": 10,
            }
        )
        expiration_close = expiry.tz_localize("America/New_York") + pd.Timedelta(
            hours=16
        )
        maturity = (expiration_close - timestamp).total_seconds() / (365 * 86400)
        option_price = bs_price(spot, 100.0, maturity, 0.03, 0.01, 0.25, "C")
        option_rows.append(
            {
                "timestamp": utc_timestamp,
                "symbol": "SPY250214C00100000",
                "open": option_price,
                "high": option_price + 0.03,
                "low": max(0.01, option_price - 0.03),
                "close": option_price,
                "volume": 10,
                "trade_count": 2,
            }
        )

    forecasts = pd.DataFrame(
        {
            "loc": [np.log(0.25**2)],
            "scale": [0.1],
            "df": [10.0],
            "iv": [0.25],
            "y": [np.nan],
        },
        index=pd.to_datetime(["2024-12-31"]),
    )
    market = pd.DataFrame(
        {"rate": [0.03], "div_yield": [0.01]},
        index=pd.to_datetime(["2024-12-31"]),
    )
    schedule = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "symbol": ["SPY250214C00100000"] * 2,
            "expiration_date": [expiry, expiry],
            "strike": [100.0, 100.0],
            "dte": [43, 42],
        }
    )
    return (
        forecasts,
        market,
        pd.DataFrame(stock_rows),
        pd.DataFrame(option_rows),
        schedule,
        timestamps,
    )


def test_intraday_engine_delays_orders_and_reconciles_daily_equity():
    forecasts, market, stocks, options, schedule, timestamps = _intraday_fixture()
    cfg = TradingConfig(
        strategy="always_long",
        horizon=1,
        hold_days=1,
        capital=100_000,
        max_net_vega=100,
        max_gross_vega=100,
        min_days_between_entries=5,
        hedge_min_shares=1,
        hedge_cost_bps=0,
        dd_kill=0.99,
        interval_scale=1.0,
    )

    result = MinuteBarEngine(
        cfg,
        forecasts,
        market,
        stocks,
        options,
        schedule,
        option_half_spread_bps=0,
    ).run()

    assert len(result["trades"]) == 1
    assert result["trades"].iloc[0]["entry_date"] > timestamps[0]
    assert result["trades"].iloc[0]["contracts"] > 0
    attributed = result["daily"][
        ["pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_resid"]
    ].sum(axis=1) - result["daily"][
        ["cost_spread", "cost_fees", "cost_hedge"]
    ].sum(axis=1)
    np.testing.assert_allclose(result["daily"]["day_pnl"], attributed)


@pytest.mark.parametrize(
    "strategy",
    [
        "prob",
        "point",
        "market_maker",
        "mm_passive",
        "always_short",
        "always_long",
    ],
)
def test_intraday_engine_accepts_every_configured_strategy(strategy):
    forecasts, market, stocks, options, schedule, _ = _intraday_fixture()
    cfg = TradingConfig(
        strategy=strategy,
        horizon=1,
        hold_days=1,
        capital=100_000,
        max_net_vega=100,
        max_gross_vega=100,
        min_days_between_entries=1,
        hedge_min_shares=1,
        hedge_cost_bps=0,
        dd_kill=0.99,
        interval_scale=1.0,
        mm_clip_frac=1.0,
    )

    result = MinuteBarEngine(
        cfg,
        forecasts,
        market,
        stocks,
        options,
        schedule,
        option_half_spread_bps=0,
    ).run()

    assert len(result["daily"]) == 2
    assert np.isfinite(result["summary"]["total_pnl"])
