import numpy as np
from scipy.stats import norm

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
    sum_cdf = np.cumsum(sum_probs)

    return sum_values, sum_cdf


def cdf_at(values, cdf, xs):
    idx = np.searchsorted(values, xs, side="right")

    out = np.zeros_like(xs, dtype=float)

    mask = idx > 0
    out[mask] = cdf[idx[mask] - 1]

    return out


def max_cdf_difference(values_a, cdf_a, values_b, cdf_b):
    xs = np.union1d(values_a, values_b)

    a = cdf_at(values_a, cdf_a, xs)
    b = cdf_at(values_b, cdf_b, xs)

    return np.max(np.abs(a - b))


def test_r_quantization_error_bound():
    rs = np.linspace(R_MIN, R_MAX, R_NUM)

    worst_error = 0.0

    for r in rs:
        rq = quantize_r(r)

        values_true, cdf_true = build_sum_distribution(
            r,
            support_r=r,
        )

        values_quant, cdf_quant = build_sum_distribution(
            rq,
            support_r=r,
        )

        error = max_cdf_difference(
            values_true,
            cdf_true,
            values_quant,
            cdf_quant,
        )

        worst_error = max(worst_error, error)

    assert worst_error < 0.015, (
        f"Worst quantization error was {worst_error}"
    )