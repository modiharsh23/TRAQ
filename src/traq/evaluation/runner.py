"""Calibrate + evaluate TRAQ and baselines for one (task, alpha, seed)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from traq.calibration.bonferroni import optimize_weight, split_alpha
from traq.calibration.conformal import compute_threshold
from traq.calibration.pac import find_maximum_train_error_allow
from traq.evaluation.metrics import evaluate_thresholds, generation_true_score, vote_members
from traq.types import CalibrationExample


@dataclass
class Splits:
    cal_first: list[CalibrationExample]
    cal_second: list[CalibrationExample]
    test: list[CalibrationExample]


def split_examples(
    examples: list[CalibrationExample], seed: int, fractions: tuple[float, float] = (0.3, 0.3)
) -> Splits:
    """Seeded shuffle into (calibration-1, calibration-2, test)."""
    idx = np.random.default_rng(seed).permutation(len(examples))
    n1 = int(len(idx) * fractions[0])
    n2 = int(len(idx) * (fractions[0] + fractions[1]))
    pick = lambda ids: [examples[i] for i in ids]  # noqa: E731
    return Splits(pick(idx[:n1]), pick(idx[n1:n2]), pick(idx[n2:]))


def fit_thresholds(
    cal: list[CalibrationExample],
    alpha_r: float,
    alpha_g: float,
    match_threshold: float,
    pac: bool,
    delta: float,
    metric: str = "rouge",
) -> tuple[float, float, bool]:
    """Thresholds for the two components. Returns (retrieval_thr, generation_thr, feasible).

    With ``pac`` the per-component alpha is replaced by the largest empirical error the PAC
    bound allows. If that is infeasible (calibration set too small) we fall back to accepting
    everything for that component, which is trivially safe.
    """
    r_scores = [ex.retrieval_true_score for ex in cal]
    g_scores = [generation_true_score(ex, match_threshold, metric) for ex in cal]
    feasible = True
    thrs = []
    for scores, a in ((r_scores, alpha_r), (g_scores, alpha_g)):
        if pac:
            a_pac = find_maximum_train_error_allow(a, delta / 2.0, len(cal)) if a > 0 else 0.0
            if a_pac is None:
                feasible = False
                thrs.append(-math.inf)
                continue
            a = a_pac
        thrs.append(compute_threshold(scores, a))
    return thrs[0], thrs[1], feasible


def evaluate_all(
    examples: list[CalibrationExample],
    alpha: float,
    seed: int,
    delta: float = 0.1,
    fractions: tuple[float, float] = (0.3, 0.3),
    match_threshold: float = 0.3,
    cluster_threshold: float = 0.7,
    weight_search: str = "grid",
    calib_match_threshold: float | None = None,
    metric: str = "rouge",
    fixed_threshold: float = 0.5,
    vote_passages: int = 5,
) -> dict[str, Any]:
    """Run Vanilla, Bonf, PAC-Bonf, TRAQ and PAC-TRAQ. Returns one flat, JSON-able dict."""
    sp = split_examples(examples, seed, fractions)
    # threshold used to decide which clusters count as "correct" when *calibrating*; the original
    # code used a stricter value there than at evaluation time. Default: same as evaluation.
    calib_mt = match_threshold if calib_match_threshold is None else calib_match_threshold
    kw = dict(match_threshold=match_threshold, cluster_threshold=cluster_threshold, metric=metric)
    out: dict[str, Any] = {
        "alpha": alpha,
        "delta": delta,
        "seed": seed,
        "n_cal_first": len(sp.cal_first),
        "n_cal_second": len(sp.cal_second),
        "n_test": len(sp.test),
        "target_coverage": 1 - alpha,
        "match_threshold": match_threshold,
        "calib_match_threshold": calib_mt,
        "metric": metric,
    }

    def record(name: str, r_thr: float, g_thr: float, feasible: bool = True, w: float = 0.5):
        m = evaluate_thresholds(sp.test, r_thr, g_thr, **kw)
        out[f"{name}_coverage"] = m.coverage
        out[f"{name}_avg_set_size"] = m.avg_set_size
        out[f"{name}_score_coverage"] = m.score_coverage
        out[f"{name}_retrieval_coverage"] = m.retrieval_coverage
        out[f"{name}_generation_coverage"] = m.generation_coverage
        out[f"{name}_feasible"] = feasible
        out[f"{name}_weight"] = w
        out[f"{name}_abstention"] = m.abstention_rate

    # Vanilla: top-1 passage, every sampled answer, no calibration
    m = evaluate_thresholds(sp.test, -math.inf, 0.0, top1_only=True, **kw)
    out["vanilla_coverage"], out["vanilla_avg_set_size"] = m.coverage, m.avg_set_size
    out["vanilla_abstention"] = m.abstention_rate

    # Fixed-threshold baseline: top-1 passage, keep answer clusters with probability >= a fixed
    # cutoff chosen a priori (not calibrated); abstains when no cluster is confident enough.
    m = evaluate_thresholds(sp.test, -math.inf, fixed_threshold, top1_only=True, **kw)
    out["fixed_coverage"], out["fixed_avg_set_size"] = m.coverage, m.avg_set_size
    out["fixed_abstention"] = m.abstention_rate
    out["fixed_threshold"] = fixed_threshold

    # Self-consistency: one answer, the majority cluster over the top passages.
    vote = lambda ex: vote_members(ex, vote_passages, cluster_threshold)  # noqa: E731
    m = evaluate_thresholds(sp.test, -math.inf, 0.0, members_fn=vote, **kw)
    out["selfcons_coverage"], out["selfcons_avg_set_size"] = m.coverage, m.avg_set_size
    out["selfcons_abstention"] = m.abstention_rate

    for pac in (False, True):
        tag = "pac_" if pac else ""

        # Bonferroni with an even split
        a_r, a_g = split_alpha(alpha, 0.5)
        r_thr, g_thr, ok = fit_thresholds(sp.cal_first, a_r, a_g, calib_mt, pac, delta, metric)
        record(f"{tag}bonf", r_thr, g_thr, ok, 0.5)

        # TRAQ: choose the split that minimises set size on the second calibration set
        def objective(w: float, pac: bool = pac) -> float:
            a_r, a_g = split_alpha(alpha, w)
            r_thr, g_thr, _ = fit_thresholds(sp.cal_first, a_r, a_g, calib_mt, pac, delta, metric)
            return evaluate_thresholds(sp.cal_second, r_thr, g_thr, **kw).avg_set_size

        w = optimize_weight(objective, method=weight_search, seed=seed)
        a_r, a_g = split_alpha(alpha, w)
        r_thr, g_thr, ok = fit_thresholds(sp.cal_first, a_r, a_g, calib_mt, pac, delta, metric)
        record(f"{tag}traq", r_thr, g_thr, ok, w)

    return out
