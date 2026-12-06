"""Typed records that replace the original 21-element tuple of pickles."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    passage_id: str
    text: str
    score: float


@dataclass
class GenerationResult:
    text: str
    logprob: float | None = None


@dataclass
class Cluster:
    """A group of semantically equivalent sampled answers."""

    members: list[str]  # unique answer strings in the cluster
    count: int  # number of samples that fell in the cluster
    prob: float  # count / total samples for this passage


@dataclass
class PassageRecord:
    passage_id: str
    retrieval_score: float
    is_gold: bool
    clusters: list[Cluster] = field(default_factory=list)


@dataclass
class CalibrationExample:
    question_id: str
    question: str
    gold_answers: list[str]
    passages: list[PassageRecord]  # sorted by retrieval_score, descending
    # Original TRAQ's generation calibration score: probability of a correct answer cluster when
    # the LLM is given the *gold* passage (a separate 30-sample generation). None -> not collected,
    # fall back to recomputing from the retrieved passages' clusters (more lenient; see README).
    gold_true_score: float | None = None

    @property
    def retrieval_true_score(self) -> float:
        """Score of the best retrieved gold passage; -inf if gold was not retrieved."""
        scores = [p.retrieval_score for p in self.passages if p.is_gold]
        return max(scores) if scores else -math.inf

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibrationExample:
        passages = [
            PassageRecord(
                passage_id=p["passage_id"],
                retrieval_score=p["retrieval_score"],
                is_gold=p["is_gold"],
                clusters=[Cluster(**c) for c in p["clusters"]],
            )
            for p in d["passages"]
        ]
        return cls(
            d["question_id"],
            d["question"],
            list(d["gold_answers"]),
            passages,
            d.get("gold_true_score"),
        )


@dataclass
class Question:
    question_id: str
    question: str
    answers: list[str]
