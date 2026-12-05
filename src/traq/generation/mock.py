"""Deterministic fake LLM for the fixture dataset (no network, no weights)."""

from __future__ import annotations

import re
import zlib

import numpy as np

from traq.generation.base import LLMBackend
from traq.types import GenerationResult

_Q = re.compile(r"capital of (\w+)\?", re.I)


class MockBackend(LLMBackend):
    """Answers "capital of X" questions. Correct with a per-question probability when the
    context states the fact, otherwise guesses a random city. Sampling is seeded by the prompt."""

    def __init__(self, seed: int = 0, n_cities: int = 30):
        self.seed, self.n_cities = seed, n_cities

    def generate(self, prompt: str, n: int = 1) -> list[GenerationResult]:
        h = zlib.crc32(prompt.encode()) ^ self.seed
        rng = np.random.default_rng(h)
        q = _Q.search(prompt)
        country = q.group(1) if q else None
        fact = (
            re.search(rf"capital of {re.escape(country)} is (\w+)", prompt.split("Context:")[-1])
            if country
            else None
        )
        # per-question skill in [0.5, 1.0], stable across passages for the same question
        skill = 0.5 + 0.5 * (zlib.crc32((country or "").encode()) % 1000) / 1000
        out = []
        for _ in range(n):
            if fact and rng.random() < skill:
                text = fact.group(1)
            else:
                text = f"Town{int(rng.integers(self.n_cities))}"
            out.append(GenerationResult(text, float(np.log(skill))))
        return out
