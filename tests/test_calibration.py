import numpy as np
import pytest

from traq.calibration import compute_threshold, optimize_weight, split_alpha


def test_threshold_is_lower_quantile():
    scores = np.arange(1, 101) / 100
    thr = compute_threshold(scores, 0.1)
    assert np.mean(scores >= thr) >= 0.9


def test_threshold_alpha_zero_accepts_all():
    assert compute_threshold([0.3, 0.9, 0.5], 0.0) == 0.3


def test_threshold_empty():
    with pytest.raises(ValueError):
        compute_threshold([], 0.1)


def test_split_alpha_sums_to_alpha():
    a, b = split_alpha(0.2, 0.3)
    assert a + b == pytest.approx(0.2)
    with pytest.raises(ValueError):
        split_alpha(0.2, 1.5)


def test_optimize_weight_finds_minimum():
    w = optimize_weight(lambda w: (w - 0.7) ** 2, n_calls=19)
    assert abs(w - 0.7) < 0.06
