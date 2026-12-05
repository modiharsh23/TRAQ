from __future__ import annotations

import numpy as np


def compute_threshold(scores, alpha: float) -> float:
    """Empirical ``alpha``-quantile (lower interpolation) of true-answer scores.

    Accepting everything with score >= threshold misses at most an ``alpha`` fraction of
    the calibration examples.
    """
    arr = np.asarray(list(scores), dtype=float)
    if arr.size == 0:
        raise ValueError("cannot compute a threshold from zero scores")
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return float(np.quantile(arr, alpha, method="lower"))
