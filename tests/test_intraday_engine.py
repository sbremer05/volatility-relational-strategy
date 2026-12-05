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


def _expiry_fixture(include_expiry_bars=False):
    session_dates = ("2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08")
    expiry = pd.Timestamp("2025-01-08")
    timestamps = []
    stock_rows = []
    option_rows = []
    for session_index, day in enumerate(session_dates):
        start = pd.Timestamp(f"{day} 15:58", tz="America/New_York")
        for minute in range(2):
            timestamp = start + pd.Timedelta(minutes=minute)
            spot = 100.0 + 0.1 * (session_index + minute)
            timestamps.append(timestamp)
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
            if session_index < 2 or include_expiry_bars:
                expiration_close = expiry.tz_localize(
                    "America/New_York"
                ) + pd.Timedelta(hours=16)
                maturity = (
                    expiration_close - timestamp
                ).total_seconds() / (365 * 86400)
                option_price = bs_price(
                    spot, 100.0, maturity, 0.03, 0.01, 0.25, "C"
                )
                option_rows.append(
                    {
                        "timestamp": utc_timestamp,
                        "symbol": "SPY250108C00100000",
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
            "date": pd.to_datetime(session_dates),
            "symbol": ["SPY250108C00100000"] * len(session_dates),
            "expiration_date": [expiry] * len(session_dates),
            "strike": [100.0] * len(session_dates),
            "dte": [6, 5, 2, 1, 0],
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
    minute = result["minute"]
    daily = result["daily"]
    assert (minute["gross_exposure"] >= minute["long_position_value"]).all()
    assert minute["gross_exposure"].max() > 0
    assert result["summary"]["max_gross_exposure"] == pytest.approx(
        minute["gross_exposure"].max()
    )
    assert result["summary"]["avg_gross_exposure_pct"] == pytest.approx(
        minute["gross_exposure_pct"].mean()
    )
    for session, observations in minute.groupby("session"):
        row = daily.loc[pd.Timestamp(session)]
        assert row["max_gross_exposure"] == pytest.approx(
            observations["gross_exposure"].max()
        )
        assert row["avg_long_position_value_pct"] == pytest.approx(
            observations["long_position_value_pct"].mean()
        )
    attributed = result["daily"][
        [
            "pnl_delta",
            "pnl_gamma",
            "pnl_theta",
            "pnl_vega",
            "pnl_expiry",
            "pnl_resid",
        ]
    ].sum(axis=1) - result["daily"][
        ["cost_spread", "cost_fees", "cost_hedge"]
    ].sum(axis=1)
    np.testing.assert_allclose(result["daily"]["day_pnl"], attributed)


def test_intraday_engine_can_use_american_option_pricing():
    forecasts, market, stocks, options, schedule, _ = _intraday_fixture()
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
        exercise_style="american",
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

    assert result["summary"]["exercise_style"] == "american"
    assert len(result["fills"]) > 0


def test_stale_option_is_modeled_and_expiry_is_settled_at_intrinsic():
    forecasts, market, stocks, options, schedule, timestamps = _expiry_fixture()
    cfg = TradingConfig(
        strategy="always_long",
        horizon=1,
        hold_days=20,
        capital=100_000,
        max_net_vega=100,
        max_gross_vega=100,
        min_days_between_entries=20,
        hedge_min_shares=1,
        hedge_cost_bps=0,
        dd_kill=0.99,
        interval_scale=1.0,
        expiry_exit_sessions=2,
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

    expired = result["trades"].query("exit_kind == 'expiry'")
    assert len(expired) == 1
    assert expired.iloc[0]["settlement_intrinsic"] == pytest.approx(0.5)
    assert expired.iloc[0]["pnl_expiry"] != 0
    assert result["summary"]["modeled_option_marks"] > 0
    assert result["fills"].query("purpose == 'entry'")["timestamp"].max() < timestamps[4]

    daily = result["daily"]
    attributed = daily[
        [
            "pnl_delta",
            "pnl_gamma",
            "pnl_theta",
            "pnl_vega",
            "pnl_expiry",
            "pnl_resid",
        ]
    ].sum(axis=1) - daily[["cost_spread", "cost_fees", "cost_hedge"]].sum(
        axis=1
    )
    np.testing.assert_allclose(daily["day_pnl"], attributed, atol=1e-6)


def test_new_entries_are_blocked_inside_expiry_exit_window():
    forecasts, market, stocks, options, schedule, timestamps = _expiry_fixture(
        include_expiry_bars=True
    )
    cfg = TradingConfig(
        strategy="always_long",
        horizon=1,
        hold_days=20,
        capital=100_000,
        max_net_vega=100,
        max_gross_vega=100,
        min_days_between_entries=1,
        hedge_min_shares=1,
        hedge_cost_bps=0,
        dd_kill=0.99,
        interval_scale=1.0,
        expiry_exit_sessions=2,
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

    entry_fills = result["fills"].query("purpose == 'entry'")
    assert not (entry_fills["timestamp"] >= timestamps[4]).any()
    assert len(result["trades"]) > 0
    assert set(result["trades"]["exit_kind"]) == {"exit"}
    assert (result["trades"]["exit_date"] < timestamps[-1]).all()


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


# ---------------------------------------------------------------------------------------------------------
# Order-book market making
# ---------------------------------------------------------------------------------------------------------
def _oscillating_fixture(minutes=60, iv_center=0.25, iv_amp=0.03):
    """Two sessions of minute bars whose option IV oscillates around the model's fair vol, so both sides can fill."""
    expiry = pd.Timestamp("2025-03-21")
    stock_rows, option_rows, stamps = [], [], []
    for day in ("2025-01-02", "2025-01-03"):
        start = pd.Timestamp(f"{day} 09:30", tz="America/New_York")
        for i in range(minutes):
            ts = start + pd.Timedelta(minutes=i)
            stamps.append(ts)
            spot = 100.0 + 0.05 * np.sin(i / 7.0)
            iv = iv_center + iv_amp * np.sin(i / 5.0)
            maturity = ((expiry.tz_localize("America/New_York") + pd.Timedelta(hours=16)) - ts).total_seconds() / (365 * 86400)
            px = float(bs_price(spot, 100.0, maturity, 0.03, 0.01, iv, "C"))
            u = ts.tz_convert("UTC")
            stock_rows.append(dict(timestamp=u, symbol="SPY", open=spot, high=spot + 0.02, low=spot - 0.02, close=spot, volume=1000, trade_count=10))
            option_rows.append(dict(timestamp=u, symbol="SPY250321C00100000", open=px, high=px, low=px, close=px, volume=40, trade_count=3))
    forecasts = pd.DataFrame({"loc": [np.log(iv_center ** 2)], "scale": [0.05], "df": [30.0], "iv": [iv_center], "y": [np.nan]},
                             index=pd.to_datetime(["2024-12-31"]))
    market = pd.DataFrame({"rate": [0.03], "div_yield": [0.01]}, index=pd.to_datetime(["2024-12-31"]))
    schedule = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"]), "symbol": ["SPY250321C00100000"] * 2,
                             "expiration_date": [expiry] * 2, "strike": [100.0] * 2, "dte": [78, 77]})
    return forecasts, market, pd.DataFrame(stock_rows), pd.DataFrame(option_rows), schedule


def _run_mm(strategy="market_maker", **kw):
    f, m, s, o, sch = _oscillating_fixture()
    base = dict(horizon=5, hold_days=5, capital=250_000, max_net_vega=3000, max_gross_vega=3000, hedge_min_shares=1,
                hedge_cost_bps=0, dd_kill=0.99, interval_scale=1.0, mm_clip_frac=0.5, mm_max_gamma_frac=0.5)
    cfg = TradingConfig(strategy=strategy, **{**base, **kw})
    return MinuteBarEngine(cfg, f, m, s, o, sch, option_half_spread_bps=0).run()


def test_market_maker_is_two_sided_and_active():
    r = _run_mm()
    fills = r["fills"]
    assert (fills["side"] > 0).sum() >= 3 and (fills["side"] < 0).sum() >= 3          # trades BOTH ends
    assert r["summary"]["n_fills"] == len(fills) and r["summary"]["book_kept"] > 0     # quotes are maintained, not re-sent
    assert r["summary"]["book_posted"] < len(r["minute"])


def test_market_maker_fill_rules_hold_in_the_engine():
    fills = _run_mm()["fills"]
    resting = fills[fills["source"].isin(["resting_cross", "gap_open"])]
    assert (resting["age_minutes"] >= 1).all()                                         # never filled by the bar it was sent from
    buys, sells = resting[resting["side"] > 0], resting[resting["side"] < 0]
    assert (buys["price"] <= buys["limit"] + 1e-9).all() and (sells["price"] >= sells["limit"] - 1e-9).all()
    taking = fills[fills["source"] == "marketable_at_post"]
    assert (taking["age_minutes"] == 0).all()                                          # data price, at the moment of sending
    assert (taking[taking["side"] > 0]["price"] <= taking[taking["side"] > 0]["limit"] + 1e-9).all()


def test_market_maker_books_reconcile_and_nets_inventory():
    r = _run_mm()
    d = r["daily"]
    attributed = d[["pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_expiry", "pnl_resid"]].sum(axis=1) - d[["cost_spread", "cost_fees", "cost_hedge"]].sum(axis=1)
    np.testing.assert_allclose(d["day_pnl"], attributed, atol=1e-6)
    assert "netted" in set(r["trades"].get("exit_kind", []))                           # opposite fills net against inventory


def test_mm_passive_never_takes_liquidity():
    r = _run_mm("mm_passive")
    assert (r["fills"]["source"] != "marketable_at_post").all()
    assert r["summary"]["n_fills"] > 0


def test_wider_uncertainty_multiplier_trades_less():
    narrow = _run_mm(mm_uncertainty_multiplier=0.1)["summary"]["n_fills"]
    wide = _run_mm(mm_uncertainty_multiplier=40.0)["summary"]["n_fills"]
    assert wide < narrow


def test_strict_mode_waits_for_a_later_bar():
    r = _run_mm(mm_immediate_fill=False)
    assert (r["fills"]["source"] != "marketable_at_post").all() and (r["fills"]["age_minutes"] >= 1).all()


def test_gamma_cap_bounds_inventory():
    r = _run_mm(mm_max_gamma_frac=0.0001)
    assert r["summary"].get("contracts_traded", 0) <= _run_mm()["summary"]["contracts_traded"]
