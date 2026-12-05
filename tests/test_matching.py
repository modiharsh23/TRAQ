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
