"""
Gateways: MockGateway (tests / dry-run rehearsal) and IBKRGateway (ib_async, PAPER ONLY).
NOTE: IBKRGateway has NOT been exercised against a live TWS/Gateway in the environment this was written in.
First session: run with --dry-run (default) and compare what it prints with what TWS shows before enabling --live-orders.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
from paper.guards import assert_paper_accounts, assert_paper_port


@dataclass
class OptQuote:
    expiry: pd.Timestamp
    strike: float
    bid: float
    ask: float
    dte: int
    conid: int = 0


class Gateway:
    account: str = ""
    def spot(self) -> float: raise NotImplementedError
    def pick_call(self, target_dte: int, min_dte: int, max_dte: int, rate: float, div: float) -> Optional[OptQuote]: raise NotImplementedError
    def option_quote(self, expiry: pd.Timestamp, strike: float) -> Optional[OptQuote]: raise NotImplementedError
    def positions(self) -> tuple[list[dict], int]: raise NotImplementedError          # ([{expiry,strike,qty}], spy_shares)
    def open_orders(self) -> list[dict]: raise NotImplementedError
    def cancel_orders(self, ids: list) -> None: raise NotImplementedError
    def place_option_limit(self, q: OptQuote, side: int, qty: int, price: float) -> str: raise NotImplementedError
    def place_shares_market(self, qty: int) -> str: raise NotImplementedError


@dataclass
class MockGateway(Gateway):
    """In-memory gateway; never touches the network."""
    spot_px: float = 700.0
    quote: Optional[OptQuote] = None
    held: list = field(default_factory=list)
    shares: int = 0
    orders: list = field(default_factory=list)
    account: str = "DUMOCK"

    def spot(self): return self.spot_px
    def pick_call(self, *a, **k): return self.quote
    def option_quote(self, expiry, strike): return self.quote
    def positions(self): return list(self.held), self.shares
    def open_orders(self): return [o for o in self.orders if o["status"] == "open"]
    def cancel_orders(self, ids):
        for o in self.orders:
            if o["id"] in ids:
                o["status"] = "cancelled"
    def place_option_limit(self, q, side, qty, price):
        oid = f"M{len(self.orders) + 1}"
        self.orders.append(dict(id=oid, kind="opt", side=side, qty=qty, price=price, strike=q.strike, status="open"))
        return oid
    def place_shares_market(self, qty):
        oid = f"M{len(self.orders) + 1}"
        self.orders.append(dict(id=oid, kind="shares", qty=qty, status="filled"))
        self.shares += qty
        return oid


class IBKRGateway(Gateway):  # pragma: no cover - requires a running TWS / IB Gateway (paper)
    def __init__(self, host="127.0.0.1", port=7497, client_id=17, market_data_type=3):
        assert_paper_port(port)
        try:
            from ib_async import IB
        except ImportError as e:
            raise SystemExit("pip install ib_async  (and enable API access in TWS/Gateway paper settings)") from e
        self.ib = IB()
        self.ib.connect(host, port, clientId=client_id, timeout=15)
        self.account = assert_paper_accounts(self.ib.managedAccounts())     # aborts unless every account is a paper account
        self.ib.reqMarketDataType(market_data_type)                         # 1 live, 2 frozen, 3 delayed, 4 delayed-frozen
        from ib_async import Stock
        self.stk = Stock("SPY", "SMART", "USD")
        self.ib.qualifyContracts(self.stk)
        self._stk_t = self.ib.reqMktData(self.stk, "", False, False)
        self._chain = None
        self._opts = {}

    def _mid(self, t):
        for v in (t.marketPrice(), t.last, t.close):
            if v and v == v and v > 0:
                return float(v)
        raise RuntimeError("no SPY price")

    def spot(self):
        self.ib.sleep(1.0)
        return self._mid(self._stk_t)

    def _contract(self, expiry, strike):
        from ib_async import Option
        key = (pd.Timestamp(expiry), float(strike))
        if key not in self._opts:
            c = Option("SPY", key[0].strftime("%Y%m%d"), key[1], "C", "SMART", multiplier="100", currency="USD")
            self.ib.qualifyContracts(c)
            self._opts[key] = (c, self.ib.reqMktData(c, "", False, False))
        return self._opts[key]

    def option_quote(self, expiry, strike):
        c, t = self._contract(expiry, strike)
        self.ib.sleep(1.5)
        if not (t.bid and t.ask and t.bid > 0 and t.ask >= t.bid):
            return None
        return OptQuote(pd.Timestamp(expiry), float(strike), float(t.bid), float(t.ask), (pd.Timestamp(expiry) - pd.Timestamp.today().normalize()).days, c.conId)

    def pick_call(self, target_dte, min_dte, max_dte, rate, div):
        import numpy as np
        if self._chain is None:
            ch = self.ib.reqSecDefOptParams(self.stk.symbol, "", self.stk.secType, self.stk.conId)
            self._chain = next(c for c in ch if c.exchange == "SMART")
        today = pd.Timestamp.today().normalize()
        exps = [pd.Timestamp(e) for e in self._chain.expirations]
        exps = [e for e in exps if min_dte <= (e - today).days <= max_dte]
        if not exps:
            return None
        exp = min(exps, key=lambda e: abs((e - today).days - target_dte))
        S, T = self.spot(), (exp - today).days / 365.0
        F = S * np.exp((rate - div) * T)
        strike = min(self._chain.strikes, key=lambda k: abs(k - F))
        return self.option_quote(exp, strike)

    def positions(self):
        opts, sh = [], 0
        for p in self.ib.positions():
            if p.contract.symbol != "SPY":
                continue
            if p.contract.secType == "STK":
                sh += int(p.position)
            elif p.contract.secType == "OPT" and p.contract.right == "C":
                opts.append(dict(expiry=pd.Timestamp(p.contract.lastTradeDateOrContractMonth), strike=float(p.contract.strike), qty=int(p.position)))
        return opts, sh

    def open_orders(self):
        return [dict(id=t.order.orderId, status="open", side=t.order.action, qty=t.order.totalQuantity, price=getattr(t.order, "lmtPrice", None),
                     conid=t.contract.conId) for t in self.ib.openTrades() if t.contract.symbol == "SPY"]

    def cancel_orders(self, ids):
        for t in self.ib.openTrades():
            if t.order.orderId in ids:
                self.ib.cancelOrder(t.order)

    def place_option_limit(self, q, side, qty, price):
        from ib_async import LimitOrder
        c, _ = self._contract(q.expiry, q.strike)
        tr = self.ib.placeOrder(c, LimitOrder("BUY" if side > 0 else "SELL", qty, round(price, 2), tif="DAY"))
        return str(tr.order.orderId)

    def place_shares_market(self, qty):
        from ib_async import MarketOrder
        tr = self.ib.placeOrder(self.stk, MarketOrder("BUY" if qty > 0 else "SELL", abs(qty)))
        return str(tr.order.orderId)
