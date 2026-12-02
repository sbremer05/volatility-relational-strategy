"""
CLI for the forecasting stage.

python main.py build-data           # parse Bloomberg xlsx -> data/processed/*.csv
python main.py validate                         # data validation report
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import PROC_DIR
from src import data_loader
from src.data_validation import validate

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def _market() -> pd.DataFrame:
    f = PROC_DIR / "market_daily.csv"
    if not f.exists():
        print("data/processed/market_daily.csv missing -> building from data/raw ...")
        return data_loader.build_processed()[0]
    return data_loader.load_processed()


def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    sub.add_parser("validate")

    a = ap.parse_args()

    if a.cmd == "build-data":
        m, o = data_loader.build_processed()
        print(f"market_daily.csv {m.shape}, options_panel.csv {o.shape} written to {PROC_DIR}")
    elif a.cmd == "validate":
        print(validate())


if __name__ == "__main__":
    sys.exit(main())