"""Bonferroni split of the error budget between retriever and generator."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

logger = logging.getLogger(__name__)


def split_alpha(alpha: float, weight: float) -> tuple[float, float]:
    """``weight`` is the retriever's share. Returns (alpha_retrieval, alpha_generation)."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    return alpha * weight, alpha * (1.0 - weight)


def optimize_weight(
    objective: Callable[[float], float],
    method: str = "grid",
    n_calls: int = 15,
    seed: int = 0,
    bounds: tuple[float, float] = (0.05, 0.95),
) -> float:
    """Return the retriever weight in ``bounds`` that minimises ``objective`` (avg set size)."""
    if method == "gp":
        try:
            from skopt import gp_minimize
            from skopt.space import Real
        except ImportError:
            logger.warning("scikit-optimize not installed; falling back to grid search")
        else:
            res = gp_minimize(
                lambda x: objective(float(x[0])),
                [Real(*bounds, name="w")],
                n_calls=n_calls,
                x0=[[0.5]],
                random_state=seed,
                acq_func="EI",
            )
            return float(res.x[0])
    grid = np.linspace(bounds[0], bounds[1], max(n_calls, 3))
    values = [objective(float(w)) for w in grid]
    # ties -> prefer the weight closest to the even split
    best = min(range(len(grid)), key=lambda i: (values[i], abs(grid[i] - 0.5)))
    return float(grid[best])
