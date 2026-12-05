"""DPR dense retriever backed by a FAISS index (needs the ``retrieval`` extra)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from traq.device import resolve_device
from traq.retrieval.base import Retriever
from traq.types import RetrievalResult

logger = logging.getLogger(__name__)


class FaissDenseRetriever(Retriever):
    """Inner-product search over pre-computed passage embeddings.

    ``index_dir`` contains ``index.faiss`` and ``passages.jsonl`` (``{"id","text"}`` per line).
    Build it with :meth:`build`.
    """

    def __init__(
        self,
        index_dir: str | Path,
        question_encoder: str = "facebook/dpr-question_encoder-multiset-base",
        device: str = "auto",
    ):
        import faiss
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer

        index_dir = Path(index_dir)
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        with open(index_dir / "passages.jsonl") as f:
            self.passages = [json.loads(line) for line in f]
        self.device = resolve_device(device)
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(question_encoder)
        self.encoder = DPRQuestionEncoder.from_pretrained(question_encoder).to(self.device).eval()

    def _encode(self, queries: list[str]) -> np.ndarray:
        import torch

        batch = self.tokenizer(queries, return_tensors="pt", padding=True, truncation=True)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.no_grad():
            emb = self.encoder(**batch).pooler_output
        return emb.cpu().numpy().astype("float32")

    def retrieve(self, queries: list[str], k: int) -> list[list[RetrievalResult]]:
        scores, ids = self.index.search(self._encode(queries), k)
        return [
            [
                RetrievalResult(str(self.passages[i]["id"]), self.passages[i]["text"], float(s))
                for s, i in zip(row_s, row_i)
                if i >= 0
            ]
            for row_s, row_i in zip(scores, ids)
        ]

    @staticmethod
    def build(
        passages: list[dict],
        out_dir: str | Path,
        context_encoder: str = "facebook/dpr-ctx_encoder-multiset-base",
        device: str = "auto",
        batch_size: int = 64,
    ) -> None:
        """Embed ``passages`` ([{"id","text"}]) and write a FAISS index to ``out_dir``."""
        import faiss
        import torch
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizer

        dev = resolve_device(device)
        tok = DPRContextEncoderTokenizer.from_pretrained(context_encoder)
        enc = DPRContextEncoder.from_pretrained(context_encoder).to(dev).eval()
        chunks = []
        for i in range(0, len(passages), batch_size):
            texts = [p["text"] for p in passages[i : i + batch_size]]
            b = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                chunks.append(
                    enc(**{k: v.to(dev) for k, v in b.items()}).pooler_output.cpu().numpy()
                )
        emb = np.concatenate(chunks).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(out_dir / "index.faiss"))
        with open(out_dir / "passages.jsonl", "w") as f:
            for p in passages:
                f.write(json.dumps({"id": str(p["id"]), "text": p["text"]}) + "\n")
