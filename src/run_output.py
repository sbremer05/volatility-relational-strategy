"""
Helpers for keeping individual experiment outputs together.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

from config import RUN_DIR


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return safe[:80] or "run"


def create_run_dir(name: str, root: Path = RUN_DIR) -> Path:
    root.mkdir(parents = True, exist_ok = True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    base = f"{timestamp}_{_safe_name(name)}"
    run_dir = root / base
    suffix = 1

    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            run_dir = root / f"{base}_{suffix}"
            suffix += 1


def write_run_details(run_dir: Path, details: dict) -> Path:
    path = run_dir / "run_details.json"
    with path.open("w", encoding = "utf-8") as f:
        json.dump(details, f, indent = 2, default = str)
        f.write("\n")
    return path
