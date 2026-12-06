"""Coverage / set-size metrics for a fixed pair of thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traq.evaluation.matching import cluster_answers, is_match
from traq.types import CalibrationExample

_GEN_SCORE_CACHE: dict = {}


def generation_true_score(
    ex: CalibrationExample, match_threshold: float, metric: str = "rouge"
) -> float:
    """Max probability of a cluster that matches a gold answer (0 if none does)."""
    key = (id(ex), match_threshold, metric)
    hit = _GEN_SCORE_CACHE.get(key)
    if hit is not None and hit[0] is ex:
        return hit[1]
    best = 0.0
    for p in ex.passages:
        for c in p.clusters:
            if c.prob > best and any(
                is_match(ex.gold_answers, m, match_threshold, metric) for m in c.members
            ):
                best = c.prob
    _GEN_SCORE_CACHE[key] = (ex, best)
    return best


@dataclass
class SetMetrics:
    coverage: float  # fraction of questions whose answer set contains a correct answer
    avg_set_size: float  # mean number of semantic clusters in the answer set
    score_coverage: float  # fraction where retrieval AND generation true scores pass thresholds
    retrieval_coverage: float
    generation_coverage: float


def answer_set(
    ex: CalibrationExample,
    retrieval_thr: float,
    generation_thr: float,
    top1_only: bool = False,
) -> list[str]:
    """Answers from retrieved passages (score >= retrieval_thr) and confident clusters."""
    members: list[str] = []
    for p in ex.passages:
        if top1_only:
            for c in p.clusters:
                members.extend(c.members)
            break
        if p.retrieval_score < retrieval_thr:
            continue
        for c in p.clusters:
            if c.prob >= generation_thr:
                members.extend(c.members)
    return members


def evaluate_thresholds(
    examples: list[CalibrationExample],
    retrieval_thr: float,
    generation_thr: float,
    match_threshold: float,
    cluster_threshold: float,
    top1_only: bool = False,
    metric: str = "rouge",
) -> SetMetrics:
    covered, sizes, score_ok, ret_ok, gen_ok = [], [], [], [], []
    for ex in examples:
        members = answer_set(ex, retrieval_thr, generation_thr, top1_only)
        covered.append(any(is_match(ex.gold_answers, m, match_threshold, metric) for m in members))
        if members:
            ids, _ = cluster_answers(members, cluster_threshold)
            sizes.append(len(set(ids.values())))
        else:
            sizes.append(0)
        r = ex.retrieval_true_score >= retrieval_thr
        g = generation_true_score(ex, match_threshold, metric) >= generation_thr
        ret_ok.append(r)
        gen_ok.append(g)
        score_ok.append(r and g)
    return SetMetrics(
        coverage=float(np.mean(covered)),
        avg_set_size=float(np.mean(sizes)),
        score_coverage=float(np.mean(score_ok)),
        retrieval_coverage=float(np.mean(ret_ok)),
        generation_coverage=float(np.mean(gen_ok)),
    )
