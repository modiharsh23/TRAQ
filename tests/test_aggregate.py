import json
import math

import numpy as np
import pytest
from scipy import stats

from traq.cli import main
from traq.evaluation.aggregate import aggregate, dedupe, mean_ci, wilson


def row(alpha, seed, cov, size=2.0, **kw):
    r = {"alpha": alpha, "seed": seed, "match_threshold": 0.3, "calib_match_threshold": 0.3}
    r["delta"] = 0.1
    r.update(kw)
    r["bonf_coverage"], r["bonf_avg_set_size"] = cov, size
    return r


def test_mean_ci_matches_scipy():
    x = [0.7, 0.75, 0.8, 0.72, 0.9]
    m, lo, hi = mean_ci(x)
    ref = stats.t.interval(0.95, len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
    assert m == pytest.approx(np.mean(x))
    assert (lo, hi) == pytest.approx(ref)


def test_mean_ci_single_point_collapses():
    assert mean_ci([0.5]) == (0.5, 0.5, 0.5)


def test_wilson_known_values():
    p, lo, hi = wilson(0, 10)
    assert p == 0 and lo == 0 and 0.2 < hi < 0.35  # textbook: [0, 0.278]
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and lo < 0.5 < hi and math.isclose(lo + hi, 1.0)
    assert math.isnan(wilson(0, 0)[0])


def test_violation_rate_counts_coverage_below_target():
    alpha = 0.2  # target 0.8
    covs = [0.85, 0.80, 0.79, 0.70]  # exactly 0.80 is NOT a violation
    s = aggregate([row(alpha, i, c) for i, c in enumerate(covs)], methods=("bonf",))[0]
    assert s.n_seeds == 4 and s.violation_rate == 0.5


def test_float_roundoff_is_not_a_violation():
    s = aggregate([row(0.1, 0, 0.9 - 1e-15)], methods=("bonf",))[0]
    assert s.violation_rate == 0.0


def test_rerun_of_same_seed_counts_once():
    rows = [row(0.2, 0, 0.5), row(0.2, 0, 0.9), row(0.2, 1, 0.9)]
    assert len(dedupe(rows)) == 2
    s = aggregate(rows, methods=("bonf",))[0]
    assert s.n_seeds == 2 and s.cov_mean == pytest.approx(0.9)


def test_different_configs_are_not_pooled():
    rows = [row(0.2, 0, 0.9), row(0.2, 0, 0.7, calib_match_threshold=0.5)]
    assert len(aggregate(rows, methods=("bonf",))) == 2


def test_aggregate_cli(tmp_path, capsys):
    f = tmp_path / "r.jsonl"
    full = {}
    for m in ("vanilla", "bonf", "traq", "pac_bonf", "pac_traq"):
        full[f"{m}_coverage"], full[f"{m}_avg_set_size"] = 0.9, 3.0
    f.write_text("\n".join(json.dumps({**row(0.2, s, 0.9), **full}) for s in range(3)))
    out = tmp_path / "s.json"
    assert main(["aggregate", "--data", str(f), "--out", str(out)]) == 0
    assert "pac_traq" in capsys.readouterr().out
    assert len(json.loads(out.read_text())) == 5


def test_plot_with_intervals(tmp_path):
    pytest.importorskip("matplotlib")
    from traq.evaluation.plot import plot_results

    f = tmp_path / "r.jsonl"
    full = {}
    for m in ("vanilla", "bonf", "traq", "pac_bonf", "pac_traq"):
        full[f"{m}_coverage"], full[f"{m}_avg_set_size"] = 0.8, 3.0
    f.write_text(
        "\n".join(json.dumps({**row(a, s, 0.8), **full}) for a in (0.1, 0.2) for s in range(3))
    )
    assert plot_results(f, tmp_path / "p.png").exists()


def test_legacy_rows_without_metric_group_with_rouge():
    old = row(0.2, 0, 0.9)
    new = row(0.2, 1, 0.9, metric="rouge")
    s = aggregate([old, new], methods=("bonf",))
    assert len(s) == 1 and s[0].n_seeds == 2
    assert len(aggregate([old, row(0.2, 1, 0.9, metric="em")], methods=("bonf",))) == 2
