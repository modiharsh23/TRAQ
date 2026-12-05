from traq.data import read_jsonl, write_jsonl


def test_roundtrip(tmp_path, small_examples):
    p = tmp_path / "x.jsonl"
    assert write_jsonl(small_examples, p) == len(small_examples)
    back = read_jsonl(p)
    assert back == small_examples
    assert [e.retrieval_true_score for e in back] == [
        e.retrieval_true_score for e in small_examples
    ]


def test_cluster_probs_sum_to_one(small_examples):
    for ex in small_examples:
        for p in ex.passages:
            assert abs(sum(c.prob for c in p.clusters) - 1) < 1e-9
