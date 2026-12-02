"""
Central configuration for the forecasting stage.

ContextSpec is the object you play with. It defines one "context" for the model:
  - which forecast horizon (forward realized-vol window) to predict,
  - how far back the features look (rv windows, return windows, ...),
  - how much history the model trains on (expanding / rolling window / exponential decay),
  - optional context-similarity weighting and regime conditioning,
  - the Bayesian prior.
Build variants with spec.with_(horizon = 10, train_window = 504) or via configs/*.yaml sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass, replace, asdict
from pathlib import Path
from typing import Optional, Tuple, Union


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
RUN_DIR = OUT_DIR / "runs"

TRADING_DAYS = 252

@dataclass(frozen = True)
class ContextSpec:
    """
    A context spec defines a single "context" for the model.
    """

    name: str = "default"

    # ---- target: forward realized volatility ------------------------------------------
    horizon: int = 21                  # trading days of future returns the model predicts RV over
    iv_source: str = "SPY_IV"          # implied vol to compare against: 'SPY_IV' or 'VIX'

    # ---- feature context: what the model looks at --------------------------------------
    rv_windows: Tuple[int, ...] = (5, 10, 21, 63)   # trailing realized-vol lookbacks (days)
    return_windows: Tuple[int, ...] = (5, 21)       # trailing log-return lookbacks (days)
    vix_change_windows: Tuple[int, ...] = (5,)      # VIX log-change lookbacks (days)
    drawdown_window: Optional[int] = 252            # drawdown from rolling max; None = off
    vol_of_vol_window: Optional[int] = 21           # std of daily VIX log-changes; None = off
    range_vol_window: Optional[int] = 21            # Parkinson high-low vol; None = off
    downside_window: Optional[int] = 21             # downside semivariance; None = off
    use_vix: bool = True                            # log VIX level
    use_spy_iv: bool = False                        # log SPY ATM IV level (Bloomberg)
    use_iv_rv_spread: bool = True                   # log(IV^2) - log(RV21^2) (variance risk premium proxy)
    use_abs_return: bool = True                     # |today's return|

    # ---- training context: what history the model learns from -------------------------
    train_window: Optional[int] = None   # keep only the most recent N usable obs; None = expanding
    min_train: int = 500                 # need at least this many usable obs before forecasting
    half_life: Optional[float] = None    # exp. decay half-life in obs (older obs matter less); None = off
    similarity_bandwidth: Optional[float] = None  # kernel width (std units): upweight obs whose
    similarity_features: Tuple[str, ...] = ("log_vix", "drawdown", "log_rv21")  # context resembles today's
    regime: Optional[str] = None         # None | 'vix_terciles' (train mostly on same-VIX-regime days)
    regime_other_weight: float = 0.15    # weight on out-of-regime obs when regime is on
    min_effective_obs: float = 150.0     # safeguard: if weights concentrate on fewer than this many obs,
                                         # blend toward uniform weights

    # ---- Bayesian model ----------------------------------------------------------------
    prior_precision: float = 10.0        # ridge strength on standardized coefficients (chosen on pre-2024 data only)
    a0: float = 2.0                      # inverse-gamma prior shape on noise variance
    b0: float = 0.5                      # inverse-gamma prior scale
    likelihood_power: Union[float, str] = "auto"   # 'auto' = 1 / horizon (discount overlapping targets)

    # ---- evaluation --------------------------------------------------------------------
    test_start: str = "2018-06-01"       # first forecast date scored out-of-sample
    eval_every: int = 1                  # forecast every k-th day (raise for faster sweeps)

    def with_(self, **kwargs) -> "ContextSpec":
        return replace(self, **kwargs)


    def feature_key(self) -> tuple:
        """
        Fields that change the feature matrix.
        
        Used to cache features in sweeps.
        """
        return (
            self.horizon,
            self.iv_source,
            self.rv_windows,
            self.return_windows,
            self.vix_change_windows,
            self.drawdown_window,
            self.vol_of_vol_window,
            self.range_vol_window,
            self.downside_window,
            self.use_vix,
            self.use_spy_iv,
            self.use_iv_rv_spread,
            self.use_abs_return
        )


    def to_dict(self) -> dict:
        return asdict(self)