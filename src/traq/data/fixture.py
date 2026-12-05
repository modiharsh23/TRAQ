"""Tiny synthetic QA dataset for tests and smoke runs: "What is the capital of CountryN?"."""

from __future__ import annotations

import numpy as np

from traq.types import Question


def make_fixture(
    n_questions: int = 50, seed: int = 0, missing_gold_frac: float = 0.08, n_cities: int = 30
) -> tuple[list[Question], dict[str, str]]:
    """Returns (questions, corpus). A fraction of questions have no gold passage in the corpus
    (so retrieval can fail), and distractor passages share words with the questions."""
    rng = np.random.default_rng(seed)
    questions: list[Question] = []
    corpus: dict[str, str] = {}
    for i in range(n_questions):
        country, city = f"Country{i}", f"City{i}"
        questions.append(Question(f"fx{i}", f"What is the capital of {country}?", [city]))
        if rng.random() >= missing_gold_frac:
            corpus[f"gold{i}"] = f"The capital of {country} is {city}."
        corpus[f"dist{i}"] = (
            f"{country} is a nation with many rivers. Its largest town is Town{int(rng.integers(n_cities))}."
        )
    return questions, corpus
