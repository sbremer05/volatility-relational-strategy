"""
Position-aware sizing: vega budget (smaller short cap), scaled by forecast confidence.
"""

from __future__ import annotations
import math
from trading.config import TradingConfig


def inventory_fraction(net_vega: float, cfg: TradingConfig) -> float:
    cap = cfg.max_net_vega if net_vega >= 0 else cfg.max_net_vega * cfg.max_short_vega_frac
    return max(-1.0, min(1.0, net_vega / cap)) if cap > 0 else 0.0


def contracts_to_trade(side: int, size_scale: float, vega_per_contract: float, net_vega: float, cfg: TradingConfig) -> int:
    """
    vega_per_contract: $ per vol point for ONE long call contract (100 shares).
    """
    if side == 0 or vega_per_contract <= 0:
        return 0
    
    cap = cfg.max_net_vega if side > 0 else cfg.max_net_vega * cfg.max_short_vega_frac
    room = max(0.0, cap - side * net_vega)
    return int(math.floor(min(room, cap * size_scale) / vega_per_contract))
