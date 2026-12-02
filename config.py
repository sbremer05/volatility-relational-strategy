"""
Central configuration for the forecasting stage.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"

TRADING_DAYS = 252