"""Hard safety checks. Orders are only ever allowed on an IBKR PAPER session."""
from __future__ import annotations
from pathlib import Path

PAPER_PORTS = {7497, 4002}          # TWS paper, IB Gateway paper (live ports 7496 / 4001 are refused)
STOP_FILE = Path("STOP")            # create this file in the working dir to halt order submission immediately


class PaperGuardError(RuntimeError):
    pass


def assert_paper_port(port: int) -> None:
    if port not in PAPER_PORTS:
        raise PaperGuardError(f"Refusing port {port}: only paper ports {sorted(PAPER_PORTS)} are allowed.")


def assert_paper_accounts(accounts: list[str]) -> str:
    """IBKR paper accounts start with 'DU' (or 'DF' for some advisor/demo). Any non-paper account aborts."""
    if not accounts:
        raise PaperGuardError("No managed accounts reported; refusing to trade.")
    bad = [a for a in accounts if not str(a).upper().startswith(("DU", "DF"))]
    if bad:
        raise PaperGuardError(f"Non-paper account(s) present: {bad}. Refusing to trade.")
    return accounts[0]


def stop_requested() -> bool:
    return STOP_FILE.exists()
