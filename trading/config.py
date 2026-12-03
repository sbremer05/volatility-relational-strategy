"""
All trading knobs. Override from CLI: --set conf_short=0.9 --set max_net_vega=2000
"""

from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from typing import Literal, Optional, Union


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
    max_total_loss: float = 0.5        # permanent halt after losing this fraction of starting capital

    # passive market maker ('mm_passive'): quote AT the market, widen with relative forecast uncertainty
    mm_model_weight: float = 0.0       # center = market mid + w*(model fair vol - 30d IV). 0 = no directional view (evidence: gap not predictive)
    mm_width_gamma: float = 0.5        # width multiplier = (scale_t / trailing median scale)^gamma
    mm_width_min_mult: float = 0.8     # <1 = step inside the market when the model is unusually certain
    mm_width_max_mult: float = 4.0
    mm_ask_mult: float = 1.25          # SAFETY SKEW: ask (short vol) side is wider than the bid side
    mm_inventory_skew: float = 2.0     # center shifts by this many half-widths at full inventory (pushes back to flat)
    mm_fill_prob: float = 0.35         # per side per day chance a quote AT the touch is hit (flow assumption, NOT estimated)
    mm_clip_frac: float = 0.10         # one fill = this fraction of max_net_vega
    mm_pull_u: float = 1e9             # PULL quotes entirely when relative uncertainty exceeds this (no new fills)
    mm_adverse_vol_pts: float = 0.0    # stress: every passive fill is worse by this many vol pts
    mm_ref_obs: int = 100              # min history for the trailing-median uncertainty reference
    mm_seed: int = 7

    # Intraday simulated-book market making ('market_maker' and 'mm_passive')
    mm_uncertainty_multiplier: float = 0.25
    mm_max_half_width_vol_pts: Optional[float] = None
    mm_book_inventory_skew: float = 0.5
    mm_requote_price_tol: float = 0.02
    mm_requote_size_tol: float = 0.25
    mm_touch_fill_prob: float = 0.5
    mm_participation: float = 0.5
    mm_max_gamma_frac: float = 0.01
    mm_immediate_fill: bool = True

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
    expiry_exit_sessions: int = 2      # stop opening/quoting and start closing this many sessions before expiry
    exercise_style: Literal["european", "american"] = "european"

    def with_(self, **kw) -> "TradingConfig":
        return replace(self, **kw)

    @property
    def hold(self) -> int:
        return self.hold_days or self.horizon

    def to_dict(self) -> dict:
        return asdict(self)
