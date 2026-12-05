"""PAC-style bound on the training error allowed for a target true error.

If the true error of a threshold is > ``eps``, the number of calibration errors out of
``n`` is Binomial(n, eps)-distributed (or stochastically larger). Observing at most ``k``
errors therefore has probability <= ``Binom(n, eps).cdf(k)``. We return the largest
``k / n`` whose cdf is still <= ``delta``: choosing a threshold whose empirical error is
<= k/n then guarantees, with probability >= 1 - delta, that the true error is <= eps.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def half_line_bound_upto_k(n: int, k: int, eps: float) -> float:
    """P[Binomial(n, eps) <= k] -- the quantity bounded by delta."""
    return float(binom.cdf(k, n, eps))


def find_maximum_train_error_allow(eps: float, delta: float, n: int) -> float | None:
    """Largest empirical error rate k/n such that P[Bin(n, eps) <= k] <= delta.

    Returns ``None`` when infeasible (even k = 0 has probability > delta, i.e. the
    calibration set is too small for this (eps, delta)).
    """
    if not 0.0 < eps < 1.0:
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    cdf = binom.cdf(np.arange(n + 1), n, eps)
    if cdf[0] > delta:
        return None
    k = int(np.searchsorted(cdf, delta, side="right")) - 1  # last index with cdf <= delta
    return k / n
