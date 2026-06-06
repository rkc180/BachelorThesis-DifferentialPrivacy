from libc.math cimport ceil, floor, isinf
from libc.stdint cimport int8_t

cimport numpy as cnp
from libcpp.vector cimport vector

from cythonImp.BitStream cimport BitBuffer, UnpackedBitBuffer
from cythonImp.buildDiscreteGaussian cimport (
    _build_discrete_gaussian_asymmetrical,
    _build_discrete_gaussian_symmetrical,
    _expand_one_sided,
    _expand_two_sided_greedy,
    _expand_two_sided_symmetric,
)
from cythonImp.knuthYao cimport (
    _build_probability_matrix,
    _get_rows_by_col,
    _knuth_yao_redraw,
    _knuth_yao_redraw_fast,
)

cdef enum:
    DIR_BOTH = 0


def consume_bitbuffer_many(BitBuffer bitbuf, Py_ssize_t n_bits):
    cdef:
        Py_ssize_t i
        unsigned long long ones = 0

    for i in range(n_bits):
        ones += bitbuf.next_bit()

    return ones


def refill_bitbuffer_many(BitBuffer bitbuf, Py_ssize_t n_refills):
    cdef Py_ssize_t i

    for i in range(n_refills):
        bitbuf._refill()


def consume_unpacked_bitbuffer_many(UnpackedBitBuffer bitbuf, Py_ssize_t n_bits):
    cdef:
        Py_ssize_t i
        unsigned long long ones = 0

    for i in range(n_bits):
        ones += bitbuf.next_bit()

    return ones


def refill_unpacked_bitbuffer_many(
    UnpackedBitBuffer bitbuf,
    Py_ssize_t n_refills
):
    cdef Py_ssize_t i

    for i in range(n_refills):
        bitbuf._refill()


def quantized_cache_lookup_many(
    cnp.ndarray[cnp.float64_t, ndim=1] r_values,
    list cache,
    int rounds,
    int r_grid,
    int min_key
):
    cdef:
        Py_ssize_t round_idx
        Py_ssize_t i
        Py_ssize_t n = r_values.shape[0]
        int key
        Py_ssize_t cache_idx
        double r
        long long total_outcomes = 0
        tuple table

    for round_idx in range(rounds):
        for i in range(n):
            r = r_values[i]
            if r < 0.0:
                key = <int>ceil(r * r_grid)
            else:
                key = <int>floor(r * r_grid)

            cache_idx = key - min_key
            table = <tuple>cache[cache_idx]
            total_outcomes += len(table[0])

    return total_outcomes


def build_discrete_gaussian_many(
    cnp.ndarray[cnp.float64_t, ndim=1] r_values,
    Py_ssize_t rounds,
    double mass_threshold,
    int start_k,
    int direction,
    double distribution_scale,
    bint symmetrical
):
    cdef:
        Py_ssize_t round_idx
        Py_ssize_t i
        Py_ssize_t j
        Py_ssize_t n = r_values.shape[0]
        long long total_outcomes = 0
        double total_prob_sum = 0.0
        Py_ssize_t prob_count
        vector[double] outcomes
        vector[double] probabilities

    for round_idx in range(rounds):
        for i in range(n):
            if direction == DIR_BOTH:
                if symmetrical:
                    _expand_two_sided_symmetric(
                        distribution_scale,
                        r_values[i],
                        mass_threshold,
                        outcomes,
                        probabilities,
                    )
                else:
                    _expand_two_sided_greedy(
                        distribution_scale,
                        r_values[i],
                        mass_threshold,
                        outcomes,
                        probabilities,
                    )
            else:
                _expand_one_sided(
                    distribution_scale,
                    r_values[i],
                    start_k,
                    direction,
                    mass_threshold,
                    outcomes,
                    probabilities,
                )

            total_outcomes += outcomes.size()
            prob_count = <Py_ssize_t>probabilities.size()
            for j in range(prob_count):
                total_prob_sum += probabilities[j]

    return total_outcomes, total_prob_sum


def build_probability_matrix_many(
    list probabilities,
    int max_bits,
    Py_ssize_t rounds
):
    cdef:
        Py_ssize_t round_idx
        Py_ssize_t prob_idx
        Py_ssize_t i
        Py_ssize_t col
        Py_ssize_t n_probs = len(probabilities)
        long long checksum = 0
        double total_size = 0.0
        double total_ones = 0.0
        cnp.ndarray[cnp.float64_t, ndim=1] probs
        cnp.ndarray[cnp.int8_t, ndim=2] matrix
        int8_t[:, :] matrix_view

    for round_idx in range(rounds):
        for prob_idx in range(n_probs):
            probs = probabilities[prob_idx]
            matrix = _build_probability_matrix(probs, max_bits)
            checksum += matrix.shape[0]
            total_size += matrix.shape[0] * matrix.shape[1]
            matrix_view = matrix
            for col in range(matrix.shape[0]):
                for i in range(matrix.shape[1]):
                    total_ones += matrix_view[col, i]

    return checksum, total_size, total_ones


def get_rows_by_col_many(
    list probabilities,
    int max_bits,
    Py_ssize_t rounds
):
    cdef:
        Py_ssize_t round_idx
        Py_ssize_t prob_idx
        Py_ssize_t col
        Py_ssize_t n_cols
        Py_ssize_t n_probs = len(probabilities)
        long long checksum = 0
        double total_cols = 0.0
        double total_entries = 0.0
        cnp.ndarray[cnp.float64_t, ndim=1] probs
        vector[vector[int]] rows_by_col

    for round_idx in range(rounds):
        for prob_idx in range(n_probs):
            probs = probabilities[prob_idx]
            rows_by_col = _get_rows_by_col(probs, max_bits)
            n_cols = <Py_ssize_t>rows_by_col.size()
            checksum += n_cols
            total_cols += n_cols
            for col in range(n_cols):
                total_entries += rows_by_col[col].size()

    return checksum, total_cols, total_entries


def build_discrete_gaussian_rows_many(
    cnp.ndarray[cnp.float64_t, ndim=1] r_values,
    Py_ssize_t rounds,
    double mass_threshold,
    int start_k,
    int direction,
    double distribution_scale,
    int max_bits,
    bint symmetrical
):
    cdef:
        Py_ssize_t round_idx
        Py_ssize_t i
        Py_ssize_t col
        Py_ssize_t n_cols
        Py_ssize_t n = r_values.shape[0]
        long long total_outcomes = 0
        double total_cols = 0.0
        double total_entries = 0.0
        tuple built
        cnp.ndarray[cnp.float64_t, ndim=1] outcomes
        cnp.ndarray[cnp.float64_t, ndim=1] probs
        vector[vector[int]] rows_by_col

    for round_idx in range(rounds):
        for i in range(n):
            if symmetrical:
                built = _build_discrete_gaussian_symmetrical(
                    r_values[i],
                    mass_threshold,
                    start_k,
                    direction,
                    distribution_scale,
                )
            else:
                built = _build_discrete_gaussian_asymmetrical(
                    r_values[i],
                    mass_threshold,
                    start_k,
                    direction,
                    distribution_scale,
                )

            outcomes = built[0]
            probs = built[1]
            rows_by_col = _get_rows_by_col(probs, max_bits)

            total_outcomes += outcomes.shape[0]
            n_cols = <Py_ssize_t>rows_by_col.size()
            total_cols += n_cols
            for col in range(n_cols):
                total_entries += rows_by_col[col].size()

    return total_outcomes, total_cols, total_entries


def knuth_yao_redraw_fast_many(
    BitBuffer bitbuf,
    vector[vector[int]] rows_by_col,
    Py_ssize_t n_samples
):
    cdef:
        Py_ssize_t i
        long long total = 0

    for i in range(n_samples):
        total += _knuth_yao_redraw_fast(bitbuf, rows_by_col)

    return total


def knuth_yao_redraw_many(
    BitBuffer bitbuf,
    cnp.ndarray[cnp.int8_t, ndim=2] probability_matrix,
    Py_ssize_t n_samples
):
    cdef:
        Py_ssize_t i
        long long total = 0

    for i in range(n_samples):
        total += _knuth_yao_redraw(bitbuf, probability_matrix)

    return total


def knuth_yao_redraw_fast_resolve_tails_many(
    BitBuffer bitbuf,
    cnp.ndarray[cnp.float64_t, ndim=1] root_outcomes,
    vector[vector[int]] root_rows_by_col,
    double r,
    double mass_threshold,
    int root_k_max,
    double distribution_scale,
    int max_bits,
    Py_ssize_t n_samples,
    bint symmetrical
):
    cdef:
        Py_ssize_t i
        int idx
        int direction
        int start_k
        int k_max
        double sampled
        double[:] outcomes_view
        cnp.ndarray[cnp.float64_t, ndim=1] tail_outcomes
        cnp.ndarray[cnp.float64_t, ndim=1] tail_probs
        vector[vector[int]] tail_rows_by_col
        tuple built
        long long total = 0
        long long root_tail_hits = 0
        long long tail_tables_built = 0
        long long tail_samples = 0
        double value_total = 0.0

    for i in range(n_samples):
        idx = _knuth_yao_redraw_fast(bitbuf, root_rows_by_col)
        total += idx
        sampled = root_outcomes[idx]

        if not isinf(sampled):
            value_total += sampled
            continue

        root_tail_hits += 1
        direction = 1 if sampled > 0.0 else 2
        start_k = root_k_max + 1

        while True:
            if symmetrical:
                built = _build_discrete_gaussian_symmetrical(
                    r,
                    mass_threshold,
                    start_k,
                    direction,
                    distribution_scale,
                )
            else:
                built = _build_discrete_gaussian_asymmetrical(
                    r,
                    mass_threshold,
                    start_k,
                    direction,
                    distribution_scale,
                )

            tail_outcomes = built[0]
            tail_probs = built[1]
            k_max = built[2]
            tail_rows_by_col = _get_rows_by_col(tail_probs, max_bits)

            tail_tables_built += 1
            idx = _knuth_yao_redraw_fast(bitbuf, tail_rows_by_col)
            total += idx
            tail_samples += 1

            outcomes_view = tail_outcomes
            sampled = outcomes_view[idx]
            if not isinf(sampled):
                value_total += sampled
                break

            direction = 1 if sampled > 0.0 else 2
            start_k = k_max + 1

    return total, root_tail_hits, tail_tables_built, tail_samples, value_total
