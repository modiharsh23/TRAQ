"""One interface for every LLM; replaces the three near-duplicate traq_*.py scripts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from traq.types import GenerationResult

PROMPT_TEMPLATE = (
    "Answer the following question based on the given context; Answer the question shortly.\n"
    "Question: '''{question}'''\n"
    "Context: '''{context}'''\n"
    "Answer:"
)


def build_prompt(question: str, context: str) -> str:
    return PROMPT_TEMPLATE.format(question=question, context=context)


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, n: int = 1) -> list[GenerationResult]:
        """Sample ``n`` answers (text + mean token logprob when the backend exposes it)."""


def make_backend(cfg: dict[str, Any]) -> LLMBackend:
    g = cfg.get("generation", {})
    name = g.get("backend", "mock")
    if name == "mock":
        from traq.generation.mock import MockBackend

        return MockBackend(seed=cfg.get("seed", 0))
    if name == "openai":
        from traq.generation.openai_backend import OpenAIBackend

        return OpenAIBackend(
            g.get("model", "gpt-3.5-turbo"), g.get("temperature", 1.0), g.get("max_tokens", 20)
        )
    if name == "llama2":
        from traq.generation.hf_backend import HFBackend

        return HFBackend(
            g.get("model", "meta-llama/Llama-2-7b-chat-hf"),
            device=cfg.get("device", "auto"),
            temperature=g.get("temperature", 1.0),
            max_new_tokens=g.get("max_tokens", 20),
        )
    raise ValueError(f"unknown generation backend {name!r}")
