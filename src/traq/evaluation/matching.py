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


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def normalize_answer(s: str) -> str:
    """SQuAD/DPR answer normalisation: lowercase, drop punctuation and articles, squeeze spaces."""
    s = _PUNCT.sub(" ", s.lower())
    return " ".join(_ARTICLES.sub(" ", s).split())


@lru_cache(maxsize=2_000_000)
def exact_match(ref: str, pred: str) -> float:
    """1.0 if the normalised strings are identical, else 0.0."""
    return float(normalize_answer(ref) == normalize_answer(pred))


@lru_cache(maxsize=2_000_000)
def token_f1(ref: str, pred: str) -> float:
    """SQuAD token F1 on normalised text (no stemming, unlike rouge1_f)."""
    r, p = normalize_answer(ref).split(), normalize_answer(pred).split()
    overlap = sum((Counter(r) & Counter(p)).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(r)
    return 2 * prec * rec / (prec + rec)


# How a generated answer is scored against one gold answer. "correct" means score >= threshold;
# for exact match the score is 0/1, so any threshold in (0, 1] means "identical after normalising".
METRICS = {"rouge": rouge1_f, "em": exact_match, "f1": token_f1}


def get_metric(name: str):
    try:
        return METRICS[name]
    except KeyError:
        raise ValueError(f"unknown metric {name!r}; choose from {sorted(METRICS)}") from None


def is_match(gold_answers: list[str], pred: str, threshold: float, metric: str = "rouge") -> bool:
    score = get_metric(metric)
    return any(score(g, pred) >= threshold for g in gold_answers)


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
