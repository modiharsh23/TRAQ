from __future__ import annotations

from abc import ABC, abstractmethod

from traq.types import RetrievalResult


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, queries: list[str], k: int) -> list[list[RetrievalResult]]:
        """Top-k passages per query, sorted by descending score."""
