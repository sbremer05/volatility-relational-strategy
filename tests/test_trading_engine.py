import numpy as np
import pandas as pd

from options.black_scholes import bs_price
from trading.config import TradingConfig
from trading.engine import Engine
from trading.quotes import Quote
from trading.signal import make_volatility_market


def _forecast_row(scale=0.1):
    return {
        "loc": np.log(0.2**2),
        "scale": scale,
        "df": 10.0,
        "iv": 0.2,
        "y": np.nan,
    }


def test_market_width_has_a_floor_and_expands_with_uncertainty():
    cfg = TradingConfig(
        strategy="market_maker",
        interval_scale=1.0,
        min_quote_half_spread_vol_pts=0.5,
    )
    wider_cfg = cfg.with_(uncertainty_multiplier=2.0)
    date = pd.Timestamp("2025-01-02")

    narrow = make_volatility_market(date, _forecast_row(0.001), 0.0, 1.0, cfg)
    wide = make_volatility_market(date, _forecast_row(0.1), 0.0, 1.0, cfg)
    wider = make_volatility_market(date, _forecast_row(0.1), 0.0, 1.0, wider_cfg)

    assert narrow.half_spread == 0.005
    assert wide.half_spread > narrow.half_spread
    assert wider.half_spread > wide.half_spread
    assert wide.bid_vol < wide.center_vol < wide.ask_vol


class _CrossingQuotes:
    label = "test crossing quotes"

    def __init__(self, mkt):
        self.mkt = mkt

    def candidates(self, date, spot):
        return ("call",), 0.005

    def get(self, date, key):
        row = self.mkt.loc[date]
        iv_bid, iv_ask = {
            pd.Timestamp("2025-01-02"): (0.149, 0.151),
            pd.Timestamp("2025-01-03"): (0.249, 0.251),
            pd.Timestamp("2025-01-06"): (0.199, 0.201),
        }[pd.Timestamp(date)]
        iv = (iv_bid + iv_ask) / 2
        expiry = pd.Timestamp(date) + pd.Timedelta(days=45)
        spot = float(row["close"])
        args = (spot, 100.0, 45 / 365, 0.02, 0.0)
        return Quote(
            key=key,
            K=100.0,
            expiry=expiry,
            bid=float(bs_price(*args, iv_bid)),
            ask=float(bs_price(*args, iv_ask)),
            mid=float(bs_price(*args, iv)),
            iv=iv,
            spot=spot,
            r=0.02,
            q=0.0,
            dte=45,
            iv_spread_pts=(iv_ask - iv_bid) * 100,
            iv_bid=iv_bid,
            iv_ask=iv_ask,
        )


def test_market_maker_takes_both_sides_and_rebalances_delta_daily():
    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    bp = pd.DataFrame([_forecast_row()] * len(dates), index=dates)
    mkt = pd.DataFrame(
        {
            "close": [100.0, 101.0, 99.0],
        },
        index=dates,
    )
    cfg = TradingConfig(
        strategy="market_maker",
        horizon=1,
        hold_days=1,
        interval_scale=1.0,
        min_days_between_entries=10,
    )

    result = Engine(cfg, bp, mkt, _CrossingQuotes(mkt)).run()

    assert result.trades["side"].tolist() == [1, -1]
    assert result.signals["buy_crossed"].tolist()[:2] == [True, False]
    assert result.signals["sell_crossed"].tolist()[:2] == [False, True]
    assert (result.daily["shares"] + result.daily["net_delta_opt"]).abs().max() <= 0.5
    assert result.daily["gross_vega"].max() <= cfg.max_gross_vega
    attributed = result.daily[
        ["pnl_delta", "pnl_gamma", "pnl_theta", "pnl_vega", "pnl_resid"]
    ].sum(axis=1) - result.daily[
        ["cost_spread", "cost_fees", "cost_hedge"]
    ].sum(axis=1)
    np.testing.assert_allclose(result.daily["day_pnl"], attributed)
