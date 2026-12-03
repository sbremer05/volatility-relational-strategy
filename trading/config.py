"""
All trading knobs. Override from CLI: --set conf_short=0.9 --set max_net_vega=2000
"""

from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from typing import Optional, Union


@dataclass(frozen=True)
class TradingConfig:
    name: str = "run"
    mode: str = "synthetic"            # 'synthetic' (BS quotes at SPY 30d IV, 2018+) | 'real' (Bloomberg contracts, 2024-09+)
    strategy: str = "prob"             # 'prob' | 'point' | 'market_maker' | 'mm_passive' | 'always_long' | 'always_short'
    horizon: int = 21                  # must match the forecast file
    hold_days: Optional[int] = None    # trading days to hold; None = horizon
    start: Optional[str] = None
    end: Optional[str] = None
    capital: float = 250_000.0

    # signal
    conf_long: float = 0.80            # buy call if P(RV^2 > (IV+m)^2) >= this
    conf_short: float = 0.85           # SAFETY SKEW: stricter bar to sell vol
    margin_vol_pts: float = 0.0        # extra edge required (vol pts) beyond the quoted half-spread
    uncertainty_multiplier: float = 1.0
    min_quote_half_spread_vol_pts: float = 0.5
    point_delta: float = 0.10
    interval_scale: Union[float, str] = "auto"   # 'auto' = leak-free rolling calibration of predictive width; 1.0 = raw
    calib_target: float = 0.80
    calib_lookback: int = 504
    calib_min_obs: int = 100

    # risk / position awareness
    max_net_vega: float = 4_000.0      # $ per vol point, long side cap
    max_gross_vega: float = 4_000.0    # total absolute $ per vol point for two-sided quotes
    max_short_vega_frac: float = 0.5   # short cap = this * max_net_vega
    inventory_skew: float = 0.10       # confidence bar shifts by this at full inventory (pushes toward flat)
    min_size_scale: float = 0.2
    min_days_between_entries: int = 5
    max_spread_vol_pts: float = 3.0    # skip if the call's quoted IV spread (ask-bid) is wider
    dd_kill: float = 0.15
    halt_days: int = 21
    mm_fill_prob: float = 0.10         # assumed fill chance when a passive limit is touched
    mm_clip_frac: float = 0.10         # passive quote size as a fraction of the vega budget

    # hedging & costs
    hedge_min_shares: int = 5
    hedge_cost_bps: float = 0.5
    fee_per_contract: float = 0.65

    # quotes
    syn_dte: int = 45
    syn_half_spread_vol_pts: float = 0.5
    max_moneyness: float = 0.05        # |ln(K/F)| limit for the chosen call
    min_dte: int = 20
    max_dte: Optional[int] = None

    def with_(self, **kw) -> "TradingConfig":
        return replace(self, **kw)

    @property
    def hold(self) -> int:
        return self.hold_days or self.horizon

    def to_dict(self) -> dict:
        return asdict(self)
