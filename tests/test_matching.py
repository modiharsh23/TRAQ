from traq.evaluation.matching import _simple_rouge1_f, cluster_answers, is_match, rouge1_f


def test_rouge_basics():
    assert rouge1_f("Paris", "Paris") == 1.0
    assert rouge1_f("Paris", "London") == 0.0
    assert 0 < _simple_rouge1_f("new york city", "new york") < 1


def test_is_match():
    assert is_match(["Barack Obama"], "Obama", 0.3)
    assert not is_match(["Barack Obama"], "Biden", 0.3)


def test_cluster_merges_near_duplicates():
    ids, counts = cluster_answers(["Paris", "Paris", "London", "paris"], 0.7)
    assert counts["Paris"] == 2
    assert ids["Paris"] == ids["paris"] != ids["London"]


def test_cached_rouge_matches_rouge_score():
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    pairs = [
        ("Linda Davis", "Reba sings with Linda Davis."),
        ("running dogs", "dog runs"),
        ("a", "b c"),
    ]
    for a, b in pairs:
        assert abs(rouge1_f(a, b) - sc.score(a, b)["rouge1"].fmeasure) < 1e-12


def test_normalize_answer():
    from traq.evaluation.matching import normalize_answer

    assert normalize_answer("The  Eiffel-Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day") == "apple day"


def test_exact_match():
    from traq.evaluation.matching import exact_match

    assert exact_match("The Beatles", "beatles.") == 1.0
    assert exact_match("Barack Obama", "Obama") == 0.0  # rouge/F1 would give partial credit


def test_token_f1_known_values():
    from traq.evaluation.matching import token_f1

    assert token_f1("Barack Obama", "Barack Obama") == 1.0
    # 1 shared token, prec 1/1, rec 1/2 -> F1 = 2/3
    assert abs(token_f1("Barack Obama", "Obama") - 2 / 3) < 1e-12
    assert token_f1("Paris", "London") == 0.0
    assert token_f1("", "") == 0.0  # empty vs empty: no overlap, must not raise


def test_f1_does_not_stem_but_rouge_does():
    from traq.evaluation.matching import token_f1

    assert rouge1_f("running dogs", "dog runs") > 0
    assert token_f1("running dogs", "dog runs") == 0.0


def test_is_match_metric_selection():
    gold = ["Barack Obama"]
    assert is_match(gold, "Obama", 0.3, "rouge")
    assert is_match(gold, "Obama", 0.3, "f1")
    assert not is_match(gold, "Obama", 0.3, "em")
    assert is_match(gold, "barack obama.", 0.3, "em")
    assert not is_match(gold, "Obama", 0.7, "f1")  # F1 = 2/3 < 0.7


def test_unknown_metric_is_an_error():
    import pytest

    with pytest.raises(ValueError, match="unknown metric"):
        is_match(["a"], "a", 0.3, "bleu")
