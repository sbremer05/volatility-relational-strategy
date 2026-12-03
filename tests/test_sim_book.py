import numpy as np
import pandas as pd
import pytest

from trading.sim_book import SimBook

T0 = pd.Timestamp("2026-06-02 09:30", tz = "America/New_York")
SYM = "SPY260717C00757000"


def ts(m):
    return T0 + pd.Timedelta(minutes = m)


def bar(o, h, l, c, v = 100):
    return {"open": o, "high": h, "low": l, "close": c, "volume": v}


def test_resting_buy_persists_and_fills_at_limit_when_traded_through():
    b = SimBook(participation = 1.0)
    o, f = b.post(symbol = SYM, side = 1, qty = 5, limit = 10.00, ts = ts(0), market_bid = 10.4, market_ask = 10.6)
    assert o is not None and f == []                                     # not marketable -> rests
    assert b.on_bar(SYM, ts(1), bar(10.5, 10.7, 10.3, 10.6)) == []        # market stayed above: nothing
    assert len(b) == 1                                                    # ...and the quote is still there
    fills = b.on_bar(SYM, ts(2), bar(10.3, 10.4, 9.9, 10.1))              # traded through 10.00
    assert len(fills) == 1 and fills[0].price == 10.00 and fills[0].source == "resting_cross" and fills[0].qty == 5
    assert fills[0].age_minutes == 2 and len(b) == 0


def test_resting_sell_fills_at_limit_when_traded_through():
    b = SimBook(participation = 1.0)
    b.post(symbol = SYM, side = -1, qty = 3, limit = 11.0, ts = ts(0), market_bid = 10.4, market_ask = 10.6)
    f = b.on_bar(SYM, ts(1), bar(10.9, 11.2, 10.8, 11.1))
    assert f[0].price == 11.0 and f[0].side == -1


def test_order_is_not_filled_by_the_bar_it_was_placed_from():
    b = SimBook(participation = 1.0)
    b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(1))
    assert b.on_bar(SYM, ts(1), bar(10.2, 10.3, 9.0, 9.5)) == []          # same timestamp: not eligible
    assert len(b.on_bar(SYM, ts(2), bar(10.2, 10.3, 9.0, 9.5))) == 1


def test_gap_through_the_quote_fills_at_the_data_open_not_our_limit():
    b = SimBook(participation = 1.0)
    b.post(symbol = SYM, side = 1, qty = 2, limit = 10.0, ts = ts(0))
    f = b.on_bar(SYM, ts(1), bar(9.4, 9.8, 9.3, 9.5))                    # market opened below our bid
    assert f[0].price == 9.4 and f[0].source == "gap_open"
    b.post(symbol = SYM, side = -1, qty = 2, limit = 11.0, ts = ts(2))
    f = b.on_bar(SYM, ts(3), bar(11.6, 11.9, 11.5, 11.7))
    assert f[0].price == 11.6 and f[0].source == "gap_open"


def test_touch_is_probabilistic_and_through_is_certain():
    for p, expect in ((0.0, 0), (1.0, 1)):
        b = SimBook(touch_fill_prob = p, participation = 1.0)
        b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(0))
        assert len(b.on_bar(SYM, ts(1), bar(10.2, 10.3, 10.0, 10.1))) == expect      # low == limit: only a touch
    b = SimBook(touch_fill_prob = 0.0, participation = 1.0)
    b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(0))
    assert len(b.on_bar(SYM, ts(1), bar(10.2, 10.3, 9.99, 10.1))) == 1               # strictly through


def test_marketable_at_post_fills_at_the_data_price_not_our_limit():
    b = SimBook()
    o, f = b.post(symbol = SYM, side = 1, qty = 4, limit = 11.00, ts = ts(0), market_bid = 10.4, market_ask = 10.6)
    assert o is None and f[0].price == 10.6 and f[0].source == "marketable_at_post" and f[0].age_minutes == 0
    o, f = b.post(symbol = SYM, side = -1, qty = 4, limit = 10.0, ts = ts(0), market_bid = 10.4, market_ask = 10.6)
    assert o is None and f[0].price == 10.4
    o, f = b.post(symbol = SYM, side = 1, qty = 4, limit = 11.00, ts = ts(0), market_bid = 10.4, market_ask = 10.6, immediate_fill = False)
    assert o is not None and f == []                                      # strict mode: wait for a later bar


def test_post_only_never_takes():
    b = SimBook()
    o, f = b.post(symbol = SYM, side = 1, qty = 1, limit = 10.9, ts = ts(0), market_bid = 10.4, market_ask = 10.6, post_only = True)
    assert f == [] and o is not None and o.limit <= 10.59 + 1e-9


def test_earliest_event_wins_pending_cross_beats_fresh_order():
    """We had a bid resting; the next bar crosses it. A fresh order sent at that same moment is evaluated against
    the data price. The resting order fills at ITS price; the fresh one at the DATA price."""
    b = SimBook(participation = 1.0)
    b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(0), market_bid = 10.4, market_ask = 10.6)
    pending = b.on_bar(SYM, ts(1), bar(10.3, 10.4, 9.9, 10.0))
    assert pending[0].price == 10.0 and pending[0].source == "resting_cross"
    o, fresh = b.post(symbol = SYM, side = 1, qty = 1, limit = 10.2, ts = ts(1), market_bid = 9.95, market_ask = 10.05)
    assert fresh[0].price == 10.05 and fresh[0].source == "marketable_at_post"


def test_participation_cap_is_shared_in_time_priority():
    b = SimBook(participation = 0.5)
    b.post(symbol = SYM, side = 1, qty = 4, limit = 10.0, ts = ts(0))
    b.post(symbol = SYM, side = 1, qty = 4, limit = 10.0, ts = ts(1))
    f = b.on_bar(SYM, ts(2), bar(10.2, 10.3, 9.0, 9.5, v = 10))           # budget = 5 contracts
    assert [x.qty for x in f] == [4, 1]                                   # earliest order first
    assert b.orders()[0].qty == 3                                         # remainder keeps resting


def test_replace_keeps_priority_when_unchanged_and_reprices_otherwise():
    b = SimBook()
    o, _ = b.post(symbol = SYM, side = 1, qty = 5, limit = 10.0, ts = ts(0))
    act, o2, _ = b.replace(o, new_limit = 10.005, new_qty = 5, ts = ts(1), price_tol = 0.02)
    assert act == "kept" and o2.created_at == ts(0)
    act, o3, _ = b.replace(o2, new_limit = 10.2, new_qty = 5, ts = ts(2), price_tol = 0.02)
    assert act == "replaced" and o3.created_at == ts(2) and o3.limit == 10.2 and len(b) == 1
    act, o4, _ = b.replace(o3, new_limit = 10.2, new_qty = 0, ts = ts(3))
    assert act == "cancelled" and len(b) == 0
    assert b.stats["posted"] == 1 and b.stats["replaced"] == 1


def test_zero_volume_bar_fills_nothing():
    b = SimBook()
    b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(0))
    assert b.on_bar(SYM, ts(1), bar(9, 9, 9, 9, v = 0)) == []


def test_cancel_all_day_orders():
    b = SimBook()
    b.post(symbol = SYM, side = 1, qty = 1, limit = 10.0, ts = ts(0))
    b.post(symbol = SYM, side = -1, qty = 1, limit = 12.0, ts = ts(0), tif = "GTC")
    assert b.cancel_all(tif = "DAY") == 1 and len(b) == 1
