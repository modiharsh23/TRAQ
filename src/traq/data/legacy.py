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


def _gold_from_dpr(dev_json: Path, queries: list[str]) -> list[list[str]]:
    """Gold answers by question text, as the original did (first match wins on duplicates).

    The DPR dev files are large (0.7-1.1 GB) and are loaded whole, so expect several GB of RAM.
    """
    import json

    with open(dev_json) as f:
        records = json.load(f)
    by_q: dict[str, list[str]] = {}
    for r in records:
        by_q.setdefault(r["question"], list(r["answers"]))
    missing = [q for q in queries if q not in by_q]
    if missing:
        raise ValueError(f"{len(missing)} questions not found in {dev_json}, e.g. {missing[0]!r}")
    return [by_q[q] for q in queries]


def convert_legacy(
    src_dir: str | Path,
    task: str,
    prefix: str = "chatgpt",
    gold_from: str | Path | None = None,
) -> list[CalibrationExample]:
    """``src_dir`` is the original ``collected_data`` folder; ``task`` e.g. nq / trivia / squad1.

    ``prefix="chatgpt"`` reads ``chatgpt_<name>_<task>.p``. ``prefix="opensource"`` reads the
    Llama-2 files, which the original stored *without* a prefix (``<name>_<task>.p``) and whose
    gold answers live in ``answers_<task>.p``. When a gold-answer file is not stored (TriviaQA,
    SQuAD), pass ``gold_from`` = the DPR ``biencoder-<task>-dev.json`` and answers are looked up
    by question text. BioASQ is not supported (its stored layout is flattened differently).
    """
    src = Path(src_dir)
    if task.split("_")[0] == "bio":
        raise NotImplementedError("BioASQ legacy data is not supported yet")
    opensource = prefix == "opensource"

    def get(name: str):
        stem = name if opensource else f"{prefix}_{name}"
        return _load(src / f"{stem}_{task}.p")

    scores, gold_scores = get("retrieved_scores"), get("retrieved_true_scores")
    queries = get("queries")
    gold_file = src / ("answers" if opensource else f"{prefix}_true_answers")
    if gold_from is not None:
        gold_answers = _gold_from_dpr(Path(gold_from), list(queries))
    elif (src / f"{gold_file.name}_{task}.p").exists():
        gold_answers = _load(src / f"{gold_file.name}_{task}.p")
    else:
        raise FileNotFoundError(
            f"no stored gold answers for task {task!r}; pass gold_from=<biencoder-{task}-dev.json>"
        )
    sem_ids, probs, occ = get("semantic_ids"), get("probs"), get("occurances")
    # stored generation scores: [prob] * repeat per matching answer, from generating with the gold
    # passage; the calibration score is their max (original code: np.max(scores))
    ts_path = src / (
        f"opensource_true_scores_{task}.p" if opensource else f"{prefix}_true_scores_{task}.p"
    )
    true_scores = _load(ts_path) if ts_path.exists() else None
    n = len(queries)
    lens = (
        scores,
        gold_scores,
        gold_answers,
        sem_ids,
        probs,
        occ,
        *([true_scores] if true_scores else []),
    )
    if not all(len(x) == n for x in lens):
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
            CalibrationExample(
                f"{task}{i}",
                queries[i],
                list(gold_answers[i]),
                passages,
                float(max(true_scores[i]))
                if true_scores is not None and len(true_scores[i])
                else None,
            )
        )
    return examples
