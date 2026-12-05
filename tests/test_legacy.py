import pickle

import numpy as np
import pytest

from traq.data.legacy import convert_legacy


def _dump(d, name, obj):
    with open(d / f"chatgpt_{name}_nq.p", "wb") as f:
        pickle.dump(obj, f)


def test_convert_tiny_legacy(tmp_path):
    scores = [np.array([5.0, 4.0], dtype=np.float32)]
    _dump(tmp_path, "retrieved_scores", scores)
    _dump(tmp_path, "retrieved_true_scores", [[np.float32(4.0)]])
    _dump(tmp_path, "queries", ["who?"])
    _dump(tmp_path, "true_answers", [["Bob"]])
    sem = [[{"Bob": 0, "Bob.": 0, "Al": 1}, {"Al": 0}]]
    _dump(tmp_path, "semantic_ids", sem)
    _dump(tmp_path, "probs", [[{0: 0.75, 1: 0.25}, {0: 1.0}]])
    _dump(tmp_path, "occurances", [[{"Bob": 2, "Bob.": 1, "Al": 1}, {"Al": 4}]])
    (ex,) = convert_legacy(tmp_path, "nq")
    assert ex.gold_answers == ["Bob"]
    assert [p.is_gold for p in ex.passages] == [False, True]
    assert ex.retrieval_true_score == pytest.approx(4.0)
    c = ex.passages[0].clusters[0]
    assert c.members == ["Bob", "Bob."] and c.count == 3 and c.prob == 0.75


def test_rejects_unsafe_pickle(tmp_path):
    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    for name in (
        "retrieved_scores",
        "retrieved_true_scores",
        "queries",
        "true_answers",
        "semantic_ids",
        "probs",
        "occurances",
    ):
        _dump(tmp_path, name, [Evil()])
    with pytest.raises(pickle.UnpicklingError):
        convert_legacy(tmp_path, "nq")
