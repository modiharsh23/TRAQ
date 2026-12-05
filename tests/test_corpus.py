import json

import pytest

from traq.cli import main
from traq.data.corpus import corpus_from_dpr, read_passages


def _dpr_file(raw, task="nq"):
    raw.mkdir(parents=True, exist_ok=True)
    recs = [
        {
            "question": "q1",
            "answers": ["a"],
            "positive_ctxs": [{"title": "T", "text": "pos one", "passage_id": "1"}],
            "hard_negative_ctxs": [{"title": "U", "text": "neg", "passage_id": "2"}],
            "negative_ctxs": [],
        },
        {
            "question": "q2",
            "answers": ["b"],
            "positive_ctxs": [{"title": "T", "text": "pos one", "passage_id": "1"}],  # duplicate
            "hard_negative_ctxs": [{"text": "no id"}],
        },
    ]
    (raw / f"biencoder-{task}-dev.json").write_text(json.dumps(recs))


def test_corpus_from_dpr_dedups(tmp_path):
    _dpr_file(tmp_path)
    c = corpus_from_dpr("nq", tmp_path)
    assert [p["id"] for p in c][:2] == ["1", "2"] and len(c) == 3
    assert c[0]["text"] == "T pos one"
    assert len(corpus_from_dpr("nq", tmp_path, limit=1)) == 2


def test_corpus_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        corpus_from_dpr("nq", tmp_path)


def test_read_passages_formats(tmp_path):
    (tmp_path / "p.jsonl").write_text('{"id": 1, "text": "x"}\n{"id": 2, "text": "y"}\n')
    (tmp_path / "p.tsv").write_text("id\ttext\ttitle\n7\tbody\tTitle\n")
    assert read_passages(tmp_path / "p.jsonl", limit=1) == [{"id": "1", "text": "x"}]
    assert read_passages(tmp_path / "p.tsv") == [{"id": "7", "text": "Title body"}]
    (tmp_path / "p.txt").write_text("x")
    with pytest.raises(ValueError):
        read_passages(tmp_path / "p.txt")


def test_build_index_requires_exactly_one_source():
    assert main(["build-index", "--task", "nq"]) == 2
    assert main(["build-index", "--task", "nq", "--from-dpr", "--passages", "x.jsonl"]) == 2
