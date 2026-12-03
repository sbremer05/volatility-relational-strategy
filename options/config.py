"""
Settings for the options layer (Black-Scholes, chain building, and contract selection).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

@dataclass(frozen = True)
class OptionsConfig:
    multiplier: int = 100               # shares per SPY option contract
    iv_lo: float = 1e-4                 # implied-vol solver bracket (decimal vol)
    iv_hi: float = 5.0
    max_leg_spread_pct: float = 0.50    # a leg quote wider than this (spread / mid) is flagged unreliable
    smile_prefer_otm: bool = True       # use the OTM-side leg for IV (calls above forward, puts below).
                                        # SPY options are American: ITM puts carry an early-exercise premium
                                        # that European Black-Scholes would misread as high IV.

    def with_(self, **kwargs) -> "OptionsConfig":
        return replace(self, **kwargs)
