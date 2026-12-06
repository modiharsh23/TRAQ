import json
import time

import numpy as np
import pytest

from traq.cli import main
from traq.evaluation import evaluate_all


def test_smoke_under_a_minute(small_examples):
    t = time.time()
    res = evaluate_all(small_examples, alpha=0.3, seed=1)
    assert time.time() - t < 60
    for m in ("vanilla", "bonf", "traq", "pac_bonf", "pac_traq"):
        assert 0 <= res[f"{m}_coverage"] <= 1
        assert res[f"{m}_avg_set_size"] >= 0
    assert 0.05 <= res["traq_weight"] <= 0.95


def test_seed_is_deterministic(small_examples):
    assert evaluate_all(small_examples, 0.3, 3) == evaluate_all(small_examples, 0.3, 3)


@pytest.mark.slow
def test_coverage_guarantee_holds_on_average(large_examples):
    alpha = 0.3
    runs = [evaluate_all(large_examples, alpha, seed=s) for s in range(10)]
    for m in ("bonf", "traq", "pac_bonf", "pac_traq"):
        cov = np.mean([r[f"{m}_coverage"] for r in runs])
        assert cov >= 1 - alpha - 0.03, (m, cov)
    # PAC variants are more conservative -> at least as large sets, at least as much coverage
    assert (
        np.mean([r["pac_bonf_coverage"] for r in runs])
        >= np.mean([r["bonf_coverage"] for r in runs]) - 0.01
    )
    # calibrated methods beat the uncalibrated top-1 baseline on coverage
    assert np.mean([r["bonf_coverage"] for r in runs]) > np.mean(
        [r["vanilla_coverage"] for r in runs]
    )


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("traq.paths.COLLECTED_DIR", tmp_path / "c")
    data, out = tmp_path / "d.jsonl", tmp_path / "r.jsonl"
    assert main(["collect", "--task", "fixture", "--limit", "60", "--out", str(data)]) == 0
    assert (
        main(
            [
                "evaluate",
                "--task",
                "fixture",
                "--alpha",
                "0.3",
                "--seed",
                "15",
                "--data",
                str(data),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    row = json.loads(out.read_text().splitlines()[0])
    assert row["alpha"] == 0.3 and row["seed"] == 15 and "pac_traq_coverage" in row
    assert main(["calibrate", "--task", "fixture", "--data", str(data)]) == 0
    assert "traq" in capsys.readouterr().out


def test_metric_strictness_ordering(small_examples):
    """EM is the strictest rule, so its answer sets can't cover more than F1's at one threshold."""
    from traq.evaluation.metrics import evaluate_thresholds

    kw = dict(match_threshold=0.3, cluster_threshold=0.7, top1_only=True)
    em = evaluate_thresholds(small_examples, -1e9, 0.0, metric="em", **kw)
    f1 = evaluate_thresholds(small_examples, -1e9, 0.0, metric="f1", **kw)
    assert em.coverage <= f1.coverage


def test_evaluate_all_records_metric(small_examples):
    res = evaluate_all(small_examples, alpha=0.3, seed=1, metric="em")
    assert res["metric"] == "em"
    assert evaluate_all(small_examples, 0.3, 1)["metric"] == "rouge"
