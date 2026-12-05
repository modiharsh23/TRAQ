"""Answer matching and clustering (rouge-1 F1 based, as in the original TRAQ)."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

_TOKEN = re.compile(r"\w+")


def _simple_rouge1_f(ref: str, pred: str) -> float:
    r, p = Counter(_TOKEN.findall(ref.lower())), Counter(_TOKEN.findall(pred.lower()))
    overlap = sum((r & p).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


@lru_cache(maxsize=1)
def _scorer():
    try:
        from rouge_score import rouge_scorer

        return rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    except ImportError:  # pragma: no cover - rouge-score is a hard dependency
        return None


def rouge1_f(ref: str, pred: str) -> float:
    scorer = _scorer()
    if scorer is None:  # pragma: no cover
        return _simple_rouge1_f(ref, pred)
    return scorer.score(ref, pred)["rouge1"].fmeasure


def is_match(gold_answers: list[str], pred: str, threshold: float) -> bool:
    return any(rouge1_f(g, pred) >= threshold for g in gold_answers)


def cluster_answers(
    answers: list[str], threshold: float = 0.7
) -> tuple[dict[str, int], dict[str, int]]:
    """Merge near-duplicate answers.

    Returns (answer -> cluster id, answer -> number of occurrences), both over unique answers
    in first-seen order.
    """
    counts: dict[str, int] = {}
    for a in answers:
        counts[a] = counts.get(a, 0) + 1
    unique = list(counts)
    ids = {a: i for i, a in enumerate(unique)}
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if rouge1_f(unique[i], unique[j]) > threshold:
                ids[unique[j]] = ids[unique[i]]
    return ids, counts
