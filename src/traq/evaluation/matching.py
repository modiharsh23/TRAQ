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
def _tokenizer():
    try:
        from rouge_score.tokenizers import DefaultTokenizer

        return DefaultTokenizer(use_stemmer=True)
    except ImportError:  # pragma: no cover - rouge-score is a hard dependency
        return None


@lru_cache(maxsize=500_000)
def _counts(s: str) -> tuple[Counter, int]:
    """Tokenise (and stem, like rouge-score) each distinct string only once."""
    tok = _tokenizer()
    toks = tok.tokenize(s) if tok else _TOKEN.findall(s.lower())
    return Counter(toks), len(toks)


@lru_cache(maxsize=2_000_000)
def rouge1_f(ref: str, pred: str) -> float:
    """Rouge-1 F1; identical to ``rouge_score`` but with cached tokenisation."""
    r, nr = _counts(ref)
    p, np_ = _counts(pred)
    overlap = sum((r & p).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / np_, overlap / nr
    return 2 * prec * rec / (prec + rec)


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
