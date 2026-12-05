"""Collect: retrieve passages, sample answers per passage, cluster, and store as JSONL."""

from __future__ import annotations

import logging
import re
import string
from collections.abc import Iterable

from tqdm import tqdm

from traq.evaluation.matching import cluster_answers
from traq.generation.base import LLMBackend, build_prompt
from traq.retrieval.base import Retriever
from traq.types import CalibrationExample, Cluster, PassageRecord, Question

logger = logging.getLogger(__name__)


def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def has_answer(answers: list[str], text: str) -> bool:
    """A passage is "gold" if it contains a normalised gold answer string."""
    t = _normalize(text)
    for a in answers:
        na = _normalize(a)
        if na and re.search(rf"\b{re.escape(na)}\b", t):
            return True
    return False


def build_clusters(texts: list[str], cluster_threshold: float) -> list[Cluster]:
    if not texts:
        return []
    ids, counts = cluster_answers(texts, cluster_threshold)
    total = len(texts)
    groups: dict[int, Cluster] = {}
    for ans, cid in ids.items():
        c = groups.setdefault(cid, Cluster(members=[], count=0, prob=0.0))
        c.members.append(ans)
        c.count += counts[ans]
    for c in groups.values():
        c.prob = c.count / total
    return list(groups.values())


def collect(
    questions: Iterable[Question],
    retriever: Retriever,
    backend: LLMBackend,
    top_k: int = 20,
    n_samples: int = 30,
    cluster_threshold: float = 0.7,
) -> list[CalibrationExample]:
    questions = list(questions)
    retrieved = retriever.retrieve([q.question for q in questions], top_k)
    examples = []
    for q, passages in tqdm(
        list(zip(questions, retrieved)), desc="collect", disable=len(questions) < 20
    ):
        recs = []
        for p in sorted(passages, key=lambda r: -r.score):
            samples = backend.generate(build_prompt(q.question, p.text), n_samples)
            recs.append(
                PassageRecord(
                    passage_id=p.passage_id,
                    retrieval_score=p.score,
                    is_gold=has_answer(q.answers, p.text),
                    clusters=build_clusters([s.text for s in samples], cluster_threshold),
                )
            )
        examples.append(CalibrationExample(q.question_id, q.question, q.answers, recs))
    return examples
