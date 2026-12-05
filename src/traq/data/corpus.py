"""Passage corpora for building a retrieval index."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from traq.paths import RAW_DIR


def corpus_from_dpr(task: str, raw_dir: Path = RAW_DIR, limit: int | None = None) -> list[dict]:
    """Pool the positive / negative passages the DPR dev file ships with, deduplicated.

    This is a laptop-scale corpus (tens of thousands of passages) -- not the 21M-passage
    Wikipedia dump -- so absolute retrieval numbers differ from the paper, but the pipeline,
    calibration and guarantee are exercised end to end. ``limit`` restricts to the first N questions.
    """
    path = Path(raw_dir) / f"biencoder-{task}-dev.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run: python scripts/download_data.py --task {task}"
        )
    with open(path) as f:
        records = json.load(f)
    seen: dict[str, str] = {}
    for rec in records[:limit] if limit else records:
        for key in ("positive_ctxs", "hard_negative_ctxs", "negative_ctxs"):
            for ctx in rec.get(key, []):
                text = f"{ctx.get('title', '')} {ctx['text']}".strip()
                pid = str(ctx.get("passage_id") or ctx.get("psg_id") or _hash(text))
                seen.setdefault(pid, text)
    return [{"id": i, "text": t} for i, t in seen.items()]


def read_passages(path: str | Path, limit: int | None = None) -> list[dict]:
    """Read ``.jsonl`` ({"id","text"} per line) or DPR-style ``.tsv`` (id, text, title)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    out: list[dict] = []
    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out.append({"id": str(d["id"]), "text": d["text"]})
                    if limit and len(out) >= limit:
                        break
    elif path.suffix == ".tsv":
        with open(path, newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if row[0] == "id":
                    continue
                title = row[2] if len(row) > 2 else ""
                out.append({"id": row[0], "text": f"{title} {row[1]}".strip()})
                if limit and len(out) >= limit:
                    break
    else:
        raise ValueError(f"unsupported passages file {path.suffix!r}; use .jsonl or .tsv")
    return out


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]
