"""
SimBroker fills at the quoted bid/ask + fees. IBKRBroker is a deliberate stub (paper trading is the last stage).
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class Broker(ABC):
    @abstractmethod
    def fill_option(self, bid, ask, qty, fee_per_contract): ...
    @abstractmethod
    def fill_shares(self, price, qty, cost_bps): ...


class SimBroker(Broker):
    def fill_option(self, bid, ask, qty, fee_per_contract):
        return (ask if qty > 0 else bid), abs(qty) * fee_per_contract      # buy at ask, sell at bid

    def fill_shares(self, price, qty, cost_bps):
        return price, abs(qty) * price * cost_bps / 1e4


class IBKRBroker(Broker):  # pragma: no cover
    PAPER_ONLY = True
    def fill_option(self, *a, **k): raise NotImplementedError("IBKR paper trading not built yet.")
    def fill_shares(self, *a, **k): raise NotImplementedError("IBKR paper trading not built yet.")
