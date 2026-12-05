"""Dataset loaders. NQ / TriviaQA / SQuAD use the DPR ``biencoder-*-dev.json`` files."""

from __future__ import annotations

import json
from pathlib import Path

from traq.paths import RAW_DIR
from traq.types import Question

DPR_TASKS = {"nq", "trivia", "squad1"}


def load_dpr_questions(
    task: str, raw_dir: Path = RAW_DIR, limit: int | None = None
) -> list[Question]:
    path = Path(raw_dir) / f"biencoder-{task}-dev.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run: python scripts/download_data.py --task {task}"
        )
    with open(path) as f:
        records = json.load(f)
    qs = [Question(f"{task}{i}", r["question"], list(r["answers"])) for i, r in enumerate(records)]
    return qs[:limit] if limit else qs


def load_bioasq_questions(raw_dir: Path = RAW_DIR, limit: int | None = None) -> list[Question]:
    path = Path(raw_dir) / "bio_fact.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; place BioASQ factoid data there.")
    with open(path) as f:
        d = json.load(f)
    qs = [
        Question(f"bio{i}", q, list(a) if isinstance(a, list) else [a])
        for i, (q, a) in enumerate(zip(d["questions"], d["answers"]))
    ]
    return qs[:limit] if limit else qs


def load_questions(task: str, limit: int | None = None) -> list[Question]:
    if task == "fixture":
        from traq.data.fixture import make_fixture

        return make_fixture(limit or 50)[0]
    if task in DPR_TASKS:
        return load_dpr_questions(task, limit=limit)
    if task == "bio":
        return load_bioasq_questions(limit=limit)
    raise ValueError(f"unknown task {task!r}; expected one of fixture, bio, {sorted(DPR_TASKS)}")
