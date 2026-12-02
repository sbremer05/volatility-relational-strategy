"""
Shared paths and constants only. Each subsystem owns its own config:

  forecasting/spec.py   ContextSpec (the learning model)
  options/config.py     Black-Scholes / chain settings
  strategy/config.py    signal, risk, sizing, hedging
  execution/config.py   costs, IBKR paper safeguards
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
RUN_DIR = OUT_DIR / "runs"
LOG_DIR = OUT_DIR / "logs"

TRADING_DAYS = 252