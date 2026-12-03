"""
Simulated limit-order book for OUR orders (the market-maker quotes), driven by minute bars.

Why this exists
    A market maker does not re-decide every minute whether to trade. It leaves quotes resting on the book, and
    whichever happens first fills it: the market trades through a quote we already had, or we send an order that is
    already marketable against the data at that moment. This module reproduces that, so quotes persist across
    minutes and fill only when the data says they would.

Fill rules  (the "earliest event wins" rule)
    1. RESTING ORDER vs. a NEW BAR (on_bar):
         Only orders created strictly BEFORE the bar are eligible (an order cannot be filled by the bar it was
         placed from: we only learn that bar at its close).
         BUY  fills if the bar traded THROUGH our limit (low < limit); if low == limit we only touched it and
              fill with probability `touch_fill_prob` (no queue-position data exists).
         SELL fills if high > limit (touch: high == limit, same probability).
         Price: our limit. If the bar OPENED already through our limit (gap: open <= limit for a buy,
         open >= limit for a sell) the market's first print came first, so we get the DATA price (the open),
         which is better than our limit.
         Size: a bar can only supply `participation` x its volume (at least 1 contract), shared by all of our
         orders in time priority (earliest created first). The remainder keeps resting.
    2. NEW ORDER at time t (post):
         If it is marketable against the data at t (buy limit >= market ask, sell limit <= market bid) it executes
         at once at the DATA price (the market ask/bid), never at our limit. Otherwise it rests on the book.
         `post_only=True` never takes: a would-be-marketable price is pulled back one tick inside the market.
    3. Replace (reprice): unchanged price and size keep their time priority; any real change is cancel + new
       order and goes to the back of the line.
    4. DAY orders are cancelled by the engine at the end of each session.

What this does NOT model (so results are optimistic in these ways): queue position behind other participants,
adverse selection beyond what the bar data shows, market impact, hidden/odd-lot liquidity. Option bars are trade
prints, so "market bid/ask" passed to post() are estimates from the last print +/- an assumed half spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

TICK = 0.01


@dataclass
class BookOrder:
    id: int
    symbol: str
    side: int                      # +1 buy, -1 sell
    qty: int                       # remaining quantity
    limit: float
    created_at: pd.Timestamp
    purpose: str = "mm"            # 'mm' | 'entry' | 'exit'
    position_id: Optional[int] = None
    tif: str = "DAY"
    orig_qty: int = 0
    quote_vol: Optional[float] = None   # vol level the price was derived from (diagnostics only)

    def __post_init__(self):
        if not self.orig_qty:
            self.orig_qty = self.qty


@dataclass
class BookFill:
    order_id: int
    symbol: str
    side: int
    qty: int
    price: float
    reference: float               # what the market was at that moment (bar close / market mid)
    timestamp: pd.Timestamp
    source: str                    # 'resting_cross' | 'gap_open' | 'marketable_at_post'
    created_at: pd.Timestamp
    purpose: str
    position_id: Optional[int]
    limit: float

    @property
    def age_minutes(self) -> float:
        return (self.timestamp - self.created_at).total_seconds() / 60.0


class SimBook:
    def __init__(self, touch_fill_prob: float = 0.5, participation: float = 0.5, seed: int = 7):
        if not 0.0 <= touch_fill_prob <= 1.0:
            raise ValueError("touch_fill_prob must be in [0, 1]")
        if participation <= 0:
            raise ValueError("participation must be positive")
        self.touch_fill_prob = touch_fill_prob
        self.participation = participation
        self.seed = seed
        self._orders: Dict[int, BookOrder] = {}
        self._next_id = 1
        self.stats = dict(posted = 0, replaced = 0, kept = 0, cancelled = 0, fills_resting = 0, fills_gap = 0,
                          fills_marketable = 0, contracts_filled = 0)

    # ------------------------------------------------------------------ inspection
    def orders(self, symbol: Optional[str] = None, side: Optional[int] = None, purpose: Optional[str] = None) -> List[BookOrder]:
        out = [o for o in self._orders.values()
               if (symbol is None or o.symbol == symbol) and (side is None or o.side == side)
               and (purpose is None or o.purpose == purpose)]
        return sorted(out, key = lambda o: (o.created_at, o.id))

    def symbols(self) -> set:
        return {o.symbol for o in self._orders.values()}

    def __len__(self):
        return len(self._orders)

    # ------------------------------------------------------------------ placing / cancelling
    def post(self, *, symbol: str, side: int, qty: int, limit: float, ts: pd.Timestamp, purpose: str = "mm",
             position_id: Optional[int] = None, tif: str = "DAY", market_bid: Optional[float] = None,
             market_ask: Optional[float] = None, post_only: bool = False, quote_vol: Optional[float] = None,
             immediate_fill: bool = True):
        """Place an order at time ts. Returns (resting BookOrder | None, [BookFill])."""
        if side not in (-1, 1) or qty <= 0 or not np.isfinite(limit) or limit <= 0:
            return None, []
        if market_bid is not None and market_ask is not None and np.isfinite(market_bid) and np.isfinite(market_ask):
            marketable = (side > 0 and limit >= market_ask) or (side < 0 and limit <= market_bid)
            if marketable and post_only:
                limit = min(limit, round(market_ask - TICK, 2)) if side > 0 else max(limit, round(market_bid + TICK, 2))
                marketable = False
            if marketable and immediate_fill:
                price = float(market_ask if side > 0 else market_bid)
                ref = 0.5 * (market_bid + market_ask)
                self.stats["fills_marketable"] += 1
                self.stats["contracts_filled"] += qty
                oid = self._next_id
                self._next_id += 1
                return None, [BookFill(oid, symbol, side, qty, price, ref, ts, "marketable_at_post", ts, purpose, position_id, limit)]
        if limit <= 0:
            return None, []
        order = self._rest(symbol, side, qty, limit, ts, purpose, position_id, tif, quote_vol)
        self.stats["posted"] += 1
        return order, []

    def _rest(self, symbol, side, qty, limit, ts, purpose, position_id, tif, quote_vol) -> BookOrder:
        order = BookOrder(self._next_id, symbol, side, int(qty), float(limit), ts, purpose, position_id, tif, quote_vol = quote_vol)
        self._next_id += 1
        self._orders[order.id] = order
        return order

    def cancel(self, order_id: int) -> bool:
        if self._orders.pop(order_id, None) is not None:
            self.stats["cancelled"] += 1
            return True
        return False

    def cancel_where(self, predicate: Callable[[BookOrder], bool]) -> int:
        ids = [i for i, o in self._orders.items() if predicate(o)]
        for i in ids:
            self.cancel(i)
        return len(ids)

    def cancel_all(self, tif: Optional[str] = None) -> int:
        return self.cancel_where(lambda o: tif is None or o.tif == tif)

    def replace(self, order: BookOrder, *, new_limit: float, new_qty: int, ts: pd.Timestamp, price_tol: float = 0.0,
                size_tol: float = 0.0, market_bid: Optional[float] = None, market_ask: Optional[float] = None,
                post_only: bool = False, quote_vol: Optional[float] = None, immediate_fill: bool = True):
        """
        Keep the resting order untouched if the change is below tolerance (keeps its time priority). Otherwise cancel
        and post a fresh order. Returns (action, resting order | None, fills) with action in {'kept','replaced','cancelled'}.
        """
        if new_qty <= 0:
            self.cancel(order.id)
            return "cancelled", None, []
        small_px = abs(new_limit - order.limit) < max(price_tol, 1e-12)
        small_sz = abs(new_qty - order.qty) <= max(size_tol * order.qty, 0.0)
        if small_px and small_sz:
            self.stats["kept"] += 1
            return "kept", order, []
        self._orders.pop(order.id, None)
        self.stats["replaced"] += 1
        posted_before = self.stats["posted"]
        o, fills = self.post(symbol = order.symbol, side = order.side, qty = new_qty, limit = new_limit, ts = ts,
                             purpose = order.purpose, position_id = order.position_id, tif = order.tif,
                             market_bid = market_bid, market_ask = market_ask, post_only = post_only,
                             quote_vol = quote_vol, immediate_fill = immediate_fill)
        self.stats["posted"] = posted_before          # a replace is counted as 'replaced', not as a fresh post
        return "replaced", o, fills

    # ------------------------------------------------------------------ new market data
    def on_bar(self, symbol: str, ts: pd.Timestamp, bar) -> List[BookFill]:
        """Process one printed minute bar for `symbol` against orders created before ts."""
        volume = float(bar.get("volume", 0.0)) if hasattr(bar, "get") else float(bar["volume"])
        if not volume > 0:
            return []
        o_, h_, l_, c_ = (float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]))
        budget = max(1, int(np.floor(volume * self.participation)))
        fills: List[BookFill] = []
        eligible = [o for o in self.orders(symbol = symbol) if o.created_at < ts]
        for o in eligible:
            if budget <= 0:
                break
            if o.side > 0:
                through, touch = l_ < o.limit - 1e-9, abs(l_ - o.limit) <= 1e-9
                gapped = o_ <= o.limit + 1e-12
            else:
                through, touch = h_ > o.limit + 1e-9, abs(h_ - o.limit) <= 1e-9
                gapped = o_ >= o.limit - 1e-12
            if not through:
                if not touch:
                    continue
                rng = np.random.default_rng((int(ts.value) % (2 ** 32), o.id, self.seed))
                if rng.random() >= self.touch_fill_prob:
                    continue
            qty = min(o.qty, budget)
            budget -= qty
            o.qty -= qty
            if gapped:
                price, src = o_, "gap_open"
                self.stats["fills_gap"] += 1
            else:
                price, src = o.limit, "resting_cross"
                self.stats["fills_resting"] += 1
            self.stats["contracts_filled"] += qty
            fills.append(BookFill(o.id, symbol, o.side, qty, float(price), c_, ts, src, o.created_at, o.purpose,
                                  o.position_id, o.limit))
            if o.qty <= 0:
                self._orders.pop(o.id, None)
        return fills
