from __future__ import annotations

import math

from traq.device import resolve_device
from traq.generation.base import LLMBackend
from traq.types import GenerationResult


class HFBackend(LLMBackend):
    """Open-source causal LM (Llama-2 etc.) through transformers. Device comes from config/env."""

    def __init__(
        self,
        model: str = "meta-llama/Llama-2-7b-chat-hf",
        device: str = "auto",
        temperature: float = 1.0,
        max_new_tokens: int = 20,
        top_p: float = 0.9,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32
        ).to(self.device)
        self.lm.eval()
        self.temperature, self.max_new_tokens, self.top_p = temperature, max_new_tokens, top_p

    def generate(self, prompt: str, n: int = 1) -> list[GenerationResult]:
        import torch

        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.lm.generate(
                **inputs,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                num_return_sequences=n,
                max_new_tokens=self.max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tok.eos_token_id,
            )
        n_prompt = inputs["input_ids"].shape[1]
        scores = self.lm.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        results = []
        for seq, sc in zip(out.sequences, scores):
            gen = seq[n_prompt:]
            text = self.tok.decode(gen, skip_special_tokens=True).strip().split("\n")[0].strip()
            mask = gen != self.tok.eos_token_id
            lp = sc[mask[: len(sc)]]
            results.append(GenerationResult(text, float(lp.mean()) if len(lp) else math.nan))
        return results
