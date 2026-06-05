from Testing.automatic.grid_params import DIR_BOTH, DISTRIBUTION_SCALE, R_MIN, R_NUM, R_MAX, MASS_THRESHOLD, START_K
from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical as build_discrete_gaussian_symmetrical_cy
from pythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical as build_discrete_gaussian_symmetrical_py, expand_one_sided as expand_one_sided_py
import numpy as np

rs = np.linspace(R_MIN, R_MAX, R_NUM)

def assert_bdg_decreasing(outcomes, probabilities, max_k):
    by_outcome = dict(zip(outcomes, probabilities))

    for k in range(max_k):
        p_k = by_outcome.get(k, 0)
        p_k_plus_1 = by_outcome.get(k + 1, 0)
        assert p_k >= p_k_plus_1, f"Probability not decreasing at k={k}: {p_k} < {p_k_plus_1}"
    for k in range(-max_k, 0):
        p_k = by_outcome.get(k, 0)
        p_k_minus_1 = by_outcome.get(k - 1, 0)
        assert p_k >= p_k_minus_1, f"Probability not decreasing at k={k}: {p_k} < {p_k_minus_1}"
        

def test_bdg_symmetrical():
    for r in rs:
        outcomes_cy, probabilities_cy, k_max_cy = build_discrete_gaussian_symmetrical_cy(r, START_K, DIR_BOTH, DISTRIBUTION_SCALE)
        outcomes_py, probabilities_py, k_max_py = build_discrete_gaussian_symmetrical_py(r, START_K, DIR_BOTH, DISTRIBUTION_SCALE)
        # Test that the probabiltiies are close enough and that the k_max values are the same, then we only have to test that the probabilities are decreasing for one of the implementations
        for k_cy, p_cy in zip(outcomes_cy, probabilities_cy):
            if k_cy in outcomes_py:
                idx_py = outcomes_py.index(k_cy)
                p_py = probabilities_py[idx_py]
                assert p_cy == p_py, f"Failed for r={r} at k={k_cy}: {p_cy} vs {p_py}"
        assert k_max_cy == k_max_py, f"Failed for r={r}"
        assert_bdg_decreasing(outcomes_cy, probabilities_cy, k_max_cy)

def test_tail_decreasing_probabilities():
    for r in rs:
        outcomes, probabilities, k_max = expand_one_sided_py(
            DISTRIBUTION_SCALE,
            r,
            START_K,
            DIR_BOTH,
            MASS_THRESHOLD,
        )

        explicit_probs = probabilities[:-1]  # exclude INF bucket

        for i in range(1, len(explicit_probs)):
            assert explicit_probs[i] <= explicit_probs[i - 1], (
                f"Tail probability not decreasing at r={r}: "
                f"{explicit_probs[i]} > {explicit_probs[i - 1]}"
            )