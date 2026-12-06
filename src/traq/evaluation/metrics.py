"""Coverage / set-size metrics for a fixed pair of thresholds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from traq.evaluation.matching import cluster_answers, is_match
from traq.types import CalibrationExample

_GEN_SCORE_CACHE: dict = {}


def generation_true_score(
    ex: CalibrationExample, match_threshold: float, metric: str = "rouge"
) -> float:
    """Generation calibration score of a question.

    Uses the stored gold-context score (original TRAQ definition) when present; otherwise the max
    probability of a retrieved-passage cluster that matches a gold answer (0 if none does).
    """
    if ex.gold_true_score is not None:
        return ex.gold_true_score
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


def vote_members(
    ex: CalibrationExample, top_m: int = 5, cluster_threshold: float = 0.7
) -> list[str]:
    """Self-consistency voting: pool the sampled answers of the top ``top_m`` passages, merge
    near-duplicates, and return the members of the single cluster with the most votes."""
    votes: dict[str, float] = {}
    for p in ex.passages[:top_m]:
        for c in p.clusters:
            for m in c.members:
                votes[m] = votes.get(m, 0.0) + c.prob / len(c.members)
    if not votes:
        return []
    ids, _ = cluster_answers(list(votes), cluster_threshold)
    weight: dict[int, float] = {}
    for a, v in votes.items():
        weight[ids[a]] = weight.get(ids[a], 0.0) + v
    best = max(weight, key=lambda k: (weight[k], -k))
    return [a for a in votes if ids[a] == best]


@dataclass
class SetMetrics:
    coverage: float  # fraction of questions whose answer set contains a correct answer
    avg_set_size: float  # mean number of semantic clusters in the answer set
    score_coverage: float  # fraction where retrieval AND generation true scores pass thresholds
    retrieval_coverage: float
    generation_coverage: float
    abstention_rate: float = 0.0  # fraction of questions with an empty answer set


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
                if c.prob >= generation_thr:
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
    members_fn: Callable[[CalibrationExample], list[str]] | None = None,
) -> SetMetrics:
    """Coverage / size / abstention of the answer sets. ``members_fn`` replaces the threshold rule
    (used by baselines that don't threshold, e.g. self-consistency voting)."""
    covered, sizes, score_ok, ret_ok, gen_ok = [], [], [], [], []
    for ex in examples:
        members = (
            members_fn(ex)
            if members_fn
            else answer_set(ex, retrieval_thr, generation_thr, top1_only)
        )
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
        abstention_rate=float(np.mean([s == 0 for s in sizes])),
    )
