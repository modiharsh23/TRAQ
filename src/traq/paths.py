"""Single source of truth for filesystem locations, so scripts run from any directory."""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("TRAQ_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT: Path = _find_root()
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
COLLECTED_DIR: Path = DATA_DIR / "collected"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
INDEX_DIR: Path = DATA_DIR / "index"


def collected_path(task: str, model: str) -> Path:
    """One JSONL file per (task, model)."""
    return COLLECTED_DIR / f"{task}__{_slug(model)}.jsonl"


def index_dir(task: str) -> Path:
    return INDEX_DIR / task


def results_path(task: str, model: str) -> Path:
    return RESULTS_DIR / f"{task}__{_slug(model)}.jsonl"


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in s)
