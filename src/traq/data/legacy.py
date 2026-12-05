"""Convert the original TRAQ pickles (``chatgpt_*_{task}.p``) into CalibrationExample JSONL.

Pickle can execute code on load, so we use an unpickler that only allows the numpy types the
original files contain and rejects everything else.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from traq.types import CalibrationExample, Cluster, PassageRecord

_ALLOWED = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),  # array-from-bytes helpers (numpy 2 pickles)
    ("numpy._core.numeric", "_frombuffer"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to unpickle {module}.{name}")


def _load(path: Path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def convert_legacy(
    src_dir: str | Path, task: str, prefix: str = "chatgpt"
) -> list[CalibrationExample]:
    """``src_dir`` is the original ``collected_data`` folder; ``task`` e.g. nq / trivia / squad1."""
    src = Path(src_dir)

    def get(name: str):
        return _load(src / f"{prefix}_{name}_{task}.p")

    scores, gold_scores = get("retrieved_scores"), get("retrieved_true_scores")
    queries, gold_answers = get("queries"), get("true_answers")
    sem_ids, probs, occ = get("semantic_ids"), get("probs"), get("occurances")
    n = len(queries)
    if not all(len(x) == n for x in (scores, gold_scores, gold_answers, sem_ids, probs, occ)):
        raise ValueError("legacy files have inconsistent lengths")

    examples = []
    for i in range(n):
        gold = [float(g) for g in gold_scores[i]]
        passages = []
        for j, s in enumerate(scores[i]):
            members: dict[int, list[str]] = {}
            counts: dict[int, int] = {}
            for answer, cid in sem_ids[i][j].items():
                members.setdefault(cid, []).append(answer)
                counts[cid] = counts.get(cid, 0) + occ[i][j][answer]
            clusters = [
                Cluster(members=m, count=counts[cid], prob=float(probs[i][j][cid]))
                for cid, m in members.items()
            ]
            passages.append(
                PassageRecord(
                    passage_id=f"{task}{i}_rank{j}",
                    retrieval_score=float(s),
                    is_gold=any(np.isclose(float(s), g) for g in gold),
                    clusters=clusters,
                )
            )
        examples.append(
            CalibrationExample(f"{task}{i}", queries[i], list(gold_answers[i]), passages)
        )
    return examples
