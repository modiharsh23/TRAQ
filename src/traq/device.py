"""Device selection from config / env. Never hard-code GPU ids."""

from __future__ import annotations

import os


def resolve_device(preference: str = "auto") -> str:
    """Return a torch device string. `TRAQ_DEVICE` overrides the config value."""
    pref = os.environ.get("TRAQ_DEVICE") or preference or "auto"
    if pref != "auto":
        return pref
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
