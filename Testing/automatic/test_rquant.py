import numpy as np

from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from grid_params import R_MIN, R_MAX, R_NUM


R_GRID = 512
ALPHA = 16
NOISE_MULTIPLIER = 2.0
CLIPPING_NORM = 2.0
NOISE_STD = NOISE_MULTIPLIER * CLIPPING_NORM
NOISE_VARIANCE = NOISE_STD ** 2
NUM_ERRORS = 20


def quantize_r(r):
    if r < 0:
        return np.ceil(r * R_GRID) / R_GRID
    return np.floor(r * R_GRID) / R_GRID


def build_sum_distribution(r, support_r):
    outcomes, probs, _ = build_discrete_gaussian_symmetrical(
        r=r,
        mass_threshold=0.999,
        start_k=0,
        direction=0,
        distribution_scale=ALPHA / NOISE_STD,
    )

    finite = np.isfinite(outcomes)

    ks = outcomes[finite].astype(int)
    probs = probs[finite]

    order = np.argsort(ks)
    ks = ks[order]
    probs = probs[order]
    probs /= probs.sum()

    sum_probs = probs.copy()

    for _ in range(NUM_ERRORS - 1):
        sum_probs = np.convolve(sum_probs, probs)

    sum_ks = np.arange(
        ks[0] * NUM_ERRORS,
        ks[-1] * NUM_ERRORS + 1
    )

    sum_values = (sum_ks - NUM_ERRORS * support_r) * ALPHA
    return sum_values, sum_probs


def total_variation_distance(values_a, probs_a, values_b, probs_b):
    xs = np.union1d(values_a, values_b)

    a = np.zeros_like(xs, dtype=float)
    b = np.zeros_like(xs, dtype=float)

    a[np.searchsorted(xs, values_a)] = probs_a
    b[np.searchsorted(xs, values_b)] = probs_b

    return 0.5 * np.sum(np.abs(a - b))


def test_r_quantization_error_bound():
    rs = np.linspace(R_MIN, R_MAX, R_NUM)

    worst_error = 0.0

    for r in rs:
        rq = quantize_r(r)

        values_true, probs_true = build_sum_distribution(
            r,
            support_r=r,
        )

        values_quant, probs_quant = build_sum_distribution(
            rq,
            support_r=r,
        )

        error = total_variation_distance(
            values_true,
            probs_true,
            values_quant,
            probs_quant,
        )

        worst_error = max(worst_error, error)

    assert worst_error <0.015, (
        f"Worst quantization error was {worst_error} "
        "(total variation distance)"
    )
