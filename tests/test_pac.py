import numpy as np
import pytest
from scipy.stats import binom

from traq.calibration.pac import find_maximum_train_error_allow as f


def brute_force(eps, delta, n):
    best = None
    for k in range(n + 1):
        if sum(binom.pmf(i, n, eps) for i in range(k + 1)) <= delta:
            best = k / n
    return best


@pytest.mark.parametrize(
    "eps,delta,n", [(0.1, 0.1, 100), (0.2, 0.05, 50), (0.3, 0.1, 200), (0.05, 0.2, 500)]
)
def test_matches_brute_force_binomial(eps, delta, n):
    assert f(eps, delta, n) == pytest.approx(brute_force(eps, delta, n))


def test_result_satisfies_bound_and_is_maximal():
    eps, delta, n = 0.15, 0.05, 120
    k = round(f(eps, delta, n) * n)
    assert binom.cdf(k, n, eps) <= delta
    assert binom.cdf(k + 1, n, eps) > delta


def test_monotone_in_eps():
    vals = [f(e, 0.1, 100) for e in np.linspace(0.05, 0.5, 10)]
    assert all(a <= b for a, b in zip(vals, vals[1:]))


def test_monotone_in_n_for_fixed_ratio_error_allow_approaches_eps():
    vals = [f(0.2, 0.1, n) for n in (50, 200, 1000, 5000)]
    assert all(a <= b + 1e-9 for a, b in zip(vals, vals[1:]))
    assert vals[-1] <= 0.2


def test_less_strict_delta_allows_more_error():
    assert f(0.2, 0.01, 100) <= f(0.2, 0.2, 100)


def test_infeasible_returns_none():
    # (1-eps)^n = 0.9^10 = 0.35 > delta
    assert f(0.1, 0.05, 10) is None


def test_original_example():
    # original repo's __main__ example: cdf(5)=0.058 <= 0.1 < cdf(6)=0.117
    assert f(0.1, 0.1, 100) == pytest.approx(0.05)


@pytest.mark.parametrize("bad", [(0.0, 0.1, 10), (1.0, 0.1, 10), (0.1, 0.0, 10), (0.1, 0.1, 0)])
def test_invalid_args(bad):
    with pytest.raises(ValueError):
        f(*bad)
