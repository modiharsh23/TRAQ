"""Tiny dependency-free retriever (hashed bag-of-words + cosine). For tests and smoke runs."""

from __future__ import annotations

import re
import zlib

import numpy as np

from traq.retrieval.base import Retriever
from traq.types import RetrievalResult

_TOKEN = re.compile(r"\w+")


class InMemoryRetriever(Retriever):
    def __init__(self, passages: dict[str, str], dim: int = 1024, scale: float = 10.0):
        self.ids = list(passages)
        self.texts = [passages[i] for i in self.ids]
        self.dim, self.scale = dim, scale
        self.matrix = np.stack([self._embed(t) for t in self.texts])

    def _embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for tok in _TOKEN.findall(text.lower()):
            v[zlib.crc32(tok.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def retrieve(self, queries: list[str], k: int) -> list[list[RetrievalResult]]:
        out = []
        for q in queries:
            scores = self.matrix @ self._embed(q) * self.scale
            top = np.argsort(-scores, kind="stable")[:k]
            out.append([RetrievalResult(self.ids[i], self.texts[i], float(scores[i])) for i in top])
        return out
