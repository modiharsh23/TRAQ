"""Aggregate per-seed results into mean +/- CI and a guarantee-violation rate.

A single run either meets coverage >= 1 - alpha or it does not; with few seeds that is
unresolvable (a 3-in-25 miss rate needs far more than 5 seeds to see). So alongside mean
coverage and set size we report the *violation rate*: the fraction of seeds whose test
coverage fell below 1 - alpha, with a Wilson interval.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

METHODS = ("vanilla", "fixed", "selfcons", "bonf", "traq", "pac_bonf", "pac_traq")
# runs are only comparable when these agree; each distinct combination is its own group
CONFIG_KEYS = ("metric", "match_threshold", "calib_match_threshold", "delta")


@dataclass
class Summary:
    alpha: float
    method: str
    n_seeds: int
    cov_mean: float
    cov_lo: float
    cov_hi: float
    size_mean: float
    size_lo: float
    size_hi: float
    violation_rate: float
    viol_lo: float
    viol_hi: float
    abstention: float  # mean fraction of empty answer sets (nan if not recorded)
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mean_ci(x: list[float] | np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and two-sided Student-t interval. With <2 points the interval collapses to the mean."""
    a = np.asarray(x, dtype=float)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    half = float(stats.t.ppf(0.5 + level / 2, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)))
    return m, m - half, m + half


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float, float]:
    """Proportion k/n with a Wilson score interval (well behaved at 0 and 1, unlike Wald)."""
    if n == 0:
        return math.nan, math.nan, math.nan
    z = float(stats.norm.ppf(0.5 + level / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def _cfg(r: dict[str, Any]) -> tuple:
    # rows written before the metric option existed were all rouge
    return tuple(r.get(k, "rouge" if k == "metric" else None) for k in CONFIG_KEYS)


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-running (alpha, seed, config) appends another line; keep the latest so seeds count once."""
    latest: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        latest[(r["alpha"], r["seed"], _cfg(r))] = r
    return list(latest.values())


def aggregate(
    rows: list[dict[str, Any]], methods: tuple[str, ...] = METHODS, level: float = 0.95
) -> list[Summary]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in dedupe(rows):
        groups[(_cfg(r), r["alpha"])].append(r)
    out = []
    for (cfg, alpha), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] or (), kv[0][1])):
        for m in methods:
            if f"{m}_coverage" not in rs[0]:
                continue
            cov = [r[f"{m}_coverage"] for r in rs]
            size = [r[f"{m}_avg_set_size"] for r in rs]
            # tolerance only guards float round-off, not a looser definition of "violation"
            k = sum(c < 1 - alpha - 1e-12 for c in cov)
            vr, vlo, vhi = wilson(k, len(rs), level)
            cm, clo, chi = mean_ci(cov, level)
            sm, slo, shi = mean_ci(size, level)
            ab = [r[f"{m}_abstention"] for r in rs if f"{m}_abstention" in r]
            out.append(
                Summary(
                    alpha, m, len(rs), cm, clo, chi, sm, slo, shi, vr, vlo, vhi,
                    float(np.mean(ab)) if ab else math.nan, dict(zip(CONFIG_KEYS, cfg)),
                )
            )  # fmt: skip
    return out


def format_table(summaries: list[Summary]) -> str:
    lines = []
    last_cfg = None
    for s in summaries:
        if s.config != last_cfg:
            last_cfg = s.config
            lines.append("")
            lines.append("config: " + ", ".join(f"{k}={v}" for k, v in s.config.items()))
            lines.append(
                f"{'alpha':>5} {'method':<9} {'n':>3} {'coverage (95% CI)':>26} "
                f"{'set size (95% CI)':>24} {'violations':>22} {'abstain':>8}"
            )
        lines.append(
            f"{s.alpha:>5.2f} {s.method:<9} {s.n_seeds:>3} "
            f"{s.cov_mean:>8.3f} [{s.cov_lo:.3f}, {s.cov_hi:.3f}] "
            f"{s.size_mean:>7.2f} [{s.size_lo:.2f}, {s.size_hi:.2f}] "
            f"{s.violation_rate:>7.1%} [{s.viol_lo:.1%}, {s.viol_hi:.1%}] {s.abstention:>8.3f}"
        )
    return "\n".join(lines).lstrip("\n")
