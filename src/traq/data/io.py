"""JSONL storage: one file per (task, model), one CalibrationExample per line."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from traq.types import CalibrationExample


def write_jsonl(examples: Iterable[CalibrationExample], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict()) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[CalibrationExample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `traq collect` first (or `traq collect --task fixture`)."
        )
    with open(path) as f:
        return [CalibrationExample.from_dict(json.loads(line)) for line in f if line.strip()]
