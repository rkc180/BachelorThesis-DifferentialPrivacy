from pythonImp.knuthYao import build_probability_matrix as build_probability_matrix_py, get_rows_by_col as get_rows_by_col_py, knuth_yao_redraw_fast_inlined as knuth_yao_redraw_fast_inlined_py
from cythonImp.knuthYao import get_rows_by_col as get_rows_by_col_cy, knuth_yao_redraw_fast as knuth_yao_redraw_fast_cy
from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical as build_discrete_gaussian_symmetrical_cy
import numpy as np
from Testing.automatic.grid_params import DIR_BOTH, DISTRIBUTION_SCALE, MAX_BITS_KY, R_MIN, R_NUM, R_MAX, MASS_THRESHOLD, START_K
import torch
from cythonImp.BitStream import BitBuffer as BitBufferCython
from pythonImp.BitBuffer import UnpackedBitBuffer as BitBufferPython
import torchcsprng as csprng

rs = [R_MIN, -0.25, 0.0, 0.25, R_MAX]
gen = csprng.create_random_device_generator("/dev/random")
bitbufcy = BitBufferCython(gen, words_per_batch=1 << 16)
bitbufpy = BitBufferPython(gen, words_per_batch=1 << 16)

n_samples = 100_000

# Building probability matrix and rows_by_col
def check_rows_by_col(probabilities):
    probability_matrix_py = build_probability_matrix_py(
        torch.tensor(probabilities, dtype=torch.float64),
        MAX_BITS_KY
    )

    rows_by_col_py = get_rows_by_col_py(probabilities, MAX_BITS_KY)
    rows_by_col_cy = get_rows_by_col_cy(probabilities, MAX_BITS_KY)

    assert [list(x) for x in rows_by_col_py] == [list(x) for x in rows_by_col_cy]

    for col, rows in enumerate(rows_by_col_py):
        for row in rows:
            assert probability_matrix_py[col, row] > 0

        for row in range(probability_matrix_py.shape[1]):
            if row not in rows:
                assert probability_matrix_py[col, row] == 0

def test_probability_matrix_and_rows_by_col():
    for r in rs:
        _, probabilities, _ = build_discrete_gaussian_symmetrical_cy(
            r, START_K, DIR_BOTH, DISTRIBUTION_SCALE
        )
        check_rows_by_col(probabilities)

def test_rows_by_col_probability_one():
    check_rows_by_col(np.array([1.0], dtype=np.float64))


# Sampling
def sample_histogram(samples, outcomes):
    counts = np.zeros(len(outcomes), dtype=np.int64)

    outcome_to_idx = {o: i for i, o in enumerate(outcomes)}

    for s in samples:
        counts[outcome_to_idx[s]] += 1

    return counts / counts.sum()

def test_knuth_yao_py_vs_cy():
    for r in rs:
        outcomes, probabilities, _ = build_discrete_gaussian_symmetrical_cy(
            r, START_K, DIR_BOTH, DISTRIBUTION_SCALE
        )

        rows_by_col = get_rows_by_col_cy(probabilities, MAX_BITS_KY)

        py_counts = np.zeros(len(probabilities), dtype=np.int64)
        cy_counts = np.zeros(len(probabilities), dtype=np.int64)

        for _ in range(n_samples):
            py_idx = knuth_yao_redraw_fast_inlined_py(bitbufpy, rows_by_col)
            cy_idx = knuth_yao_redraw_fast_cy(bitbufcy, rows_by_col)

            py_counts[py_idx] += 1
            cy_counts[cy_idx] += 1

        py_hist = py_counts / n_samples
        cy_hist = cy_counts / n_samples

        assert np.allclose(py_hist, cy_hist, atol=5e-3), (
            f"Failed for r={r}"
        )

def test_knuth_yao_matches_distribution():
    for r in rs:
        _, probabilities, _ = build_discrete_gaussian_symmetrical_cy(
            r, START_K, DIR_BOTH, DISTRIBUTION_SCALE
        )

        rows_by_col = get_rows_by_col_cy(probabilities, MAX_BITS_KY)

        counts = np.zeros(len(probabilities), dtype=np.int64)

        for _ in range(n_samples):
            idx = knuth_yao_redraw_fast_cy(bitbufcy, rows_by_col)
            counts[idx] += 1

        empirical = counts / n_samples

        l1_error = np.sum(np.abs(empirical - probabilities))

        assert l1_error < 0.03, (
            f"Failed for r={r}: L1 error={l1_error}"
        )