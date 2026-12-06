from traq.collect import collect
from traq.data.fixture import make_fixture
from traq.evaluation.metrics import generation_true_score
from traq.generation import MockBackend
from traq.retrieval import InMemoryRetriever
from traq.types import CalibrationExample, PassageRecord


def _run(**kw):
    questions, corpus = make_fixture(120, seed=3)
    return collect(
        questions, InMemoryRetriever(corpus), MockBackend(0), top_k=3, n_samples=10, **kw
    ), questions


def test_default_keeps_only_feasible_questions_with_gold_score():
    ex, questions = _run()
    assert 0 < len(ex) < len(questions)  # some fixture questions have no gold passage
    for e in ex:
        assert any(p.is_gold for p in e.passages)
        assert e.gold_true_score is not None and e.gold_true_score > 0


def test_no_gold_context_keeps_all_and_leaves_score_unset():
    ex, questions = _run(gold_context=False, drop_infeasible=False)
    assert len(ex) == len(questions)
    assert all(e.gold_true_score is None for e in ex)


def test_stored_gold_score_overrides_recomputation():
    p = PassageRecord("p", 1.0, True, [])  # no clusters: recomputation would give 0.0
    e = CalibrationExample("q", "q?", ["a"], [p], gold_true_score=0.73)
    assert generation_true_score(e, 0.3) == 0.73
    e2 = CalibrationExample("q", "q?", ["a"], [p])
    assert generation_true_score(e2, 0.3) == 0.0
