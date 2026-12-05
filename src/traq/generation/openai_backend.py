from __future__ import annotations

import math

from traq.generation.base import LLMBackend
from traq.types import GenerationResult


class OpenAIBackend(LLMBackend):
    """OpenAI chat-completions backend (openai>=1.0). Reads OPENAI_API_KEY from env/.env."""

    def __init__(
        self, model: str = "gpt-3.5-turbo", temperature: float = 1.0, max_tokens: int = 20
    ):
        from dotenv import load_dotenv  # optional convenience
        from openai import OpenAI

        load_dotenv()
        self.client = OpenAI()
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def generate(self, prompt: str, n: int = 1) -> list[GenerationResult]:
        from tenacity import retry, stop_after_attempt, wait_random_exponential

        @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
        def call():
            return self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                n=n,
                logprobs=True,
            )

        resp = call()
        out = []
        for ch in resp.choices:
            lps = [t.logprob for t in (ch.logprobs.content if ch.logprobs else []) or []]
            out.append(
                GenerationResult(
                    (ch.message.content or "").strip(), sum(lps) / len(lps) if lps else math.nan
                )
            )
        return out
