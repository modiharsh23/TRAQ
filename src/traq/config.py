"""YAML config with dotted CLI overrides (``--set alpha=0.1 --set generation.n_samples=10``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from traq.paths import CONFIG_DIR


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> dict[str, Any]:
    path = Path(path) if path else CONFIG_DIR / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def _set_dotted(cfg: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
