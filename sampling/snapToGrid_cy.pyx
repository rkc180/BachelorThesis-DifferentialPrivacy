import numpy as np
cimport numpy as cnp
from libc.math cimport floor, INFINITY
from libc.stdint cimport uint64_t, int8_t
from posix.time cimport timespec, clock_gettime, CLOCK_MONOTONIC
from BitStream_cy cimport BitBuffer

from knuthYao_cy cimport knuth_yao_redraw
from buildDiscreteGaussian_cy cimport (
    DIR_BOTH,
    DIR_NEG,
    DIR_POS,
    _build_discrete_gaussian_asymmetrical,
    _build_discrete_gaussian_symmetrical
)
from knuthYao_cy cimport _build_probability_matrix_from_view

cache_sym_tables = {} # Type is Symmetric sampling table
cdef int R_GRID = 1024 # Amount of bins for prob distributions based on r (only in symmetric case)


cdef class SymmetricSamplingTable:
    cdef cnp.float64_t[:] outcomes
    cdef int8_t[:, :] probability_matrix
    cdef int k_max

# Helper used to track timings 
cdef inline uint64_t monotonic_ns():
    cdef timespec ts
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return <uint64_t>ts.tv_sec * 1000000000 + <uint64_t>ts.tv_nsec


cdef inline bint _is_tail_sentinel(double value):
    return value == INFINITY or value == -INFINITY

# returns SST if cached, otherwise calcualtes, caches and returns the result
cdef inline SymmetricSamplingTable _get_symmetric_sampling_table(
    double r,
    double distribution_scale,
    double mass_threshold
):
    cdef int r_idx = <int>(r * R_GRID + 0.5)
    cdef object key = (r_idx, distribution_scale, mass_threshold, 64)
    cdef object cached = cache_sym_tables.get(key)
    cdef SymmetricSamplingTable table
    cdef object outcomes_obj
    cdef object probabilities_obj
    cdef object matrix_obj

    if cached is not None:
        return <SymmetricSamplingTable>cached

    outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
        r=r,
        start_k=0,
        direction=DIR_BOTH,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    matrix_obj = _build_probability_matrix_from_view(
        probabilities_obj,
        max_bits=64,
        validate=False
    )

    table = SymmetricSamplingTable()
    table.outcomes = outcomes_obj
    table.probability_matrix = matrix_obj
    table.k_max = k_max
    cache_sym_tables[key] = table

    return table


cpdef sample_snapped_point(
    double fx,
    double alpha,
    double gamma,
    double sigma,
    BitBuffer bitbuf,
    bint symmetric=False,
    bint verbose=False,
    bint timings=False
):
    cdef:
        double m, r, distribution_scale
        int start_k = 0
        int neg_k = 0
        int pos_k = 0
        int neg_k_max, pos_k_max, k_max
        double mass_threshold = 0.95

        uint64_t buildTimeNs = 0
        uint64_t buildMatrixTimeNs = 0
        uint64_t drawTimeNs = 0

        SymmetricSamplingTable sym_table
        cnp.float64_t[:] outcomes
        cnp.float64_t[:] probabilities
        int8_t[:, :] P
        int idx
        double sampled_k
        double snapped_point

        uint64_t startTimeNs
        int direction = DIR_BOTH

    # compute m and r
    m = floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sigma

    if timings:
        while True:
            neg_k_max = 0
            pos_k_max = 0
            k_max = 0

            startTimeNs = monotonic_ns()

            # If "base case" we can use the caching
            if symmetric and direction == DIR_BOTH and start_k == 0:
                sym_table = _get_symmetric_sampling_table(
                    r=r,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold
                )
                outcomes = sym_table.outcomes
                P = sym_table.probability_matrix
                k_max = sym_table.k_max
            # If we are not in the "base case" we need to calculate the table without caching (i.e sampling from tail)
            elif symmetric:
                outcomes, probabilities, k_max = _build_discrete_gaussian_symmetrical(
                    r=r,
                    start_k=start_k,
                    direction=direction,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold
                )
            # Assymetric case is not currently used but was added to check if it improved bit usage when sampling (it did not)
            else:
                outcomes, probabilities, neg_k_max, pos_k_max = _build_discrete_gaussian_asymmetrical(
                    r=r,
                    pos_k=pos_k,
                    neg_k=neg_k,
                    direction=direction,
                    mass_threshold=mass_threshold,
                    distribution_scale=distribution_scale
                )

            buildTimeNs += monotonic_ns() - startTimeNs

            # Using cache for the "base case" so it has already been calculated and the cost is actually in the build dist step for this case
            if symmetric and direction == DIR_BOTH and start_k == 0:
                pass
            # Otherwise build the probability matrix
            else:
                startTimeNs = monotonic_ns()

                P = _build_probability_matrix_from_view(
                    probabilities,
                    max_bits=64,
                    validate=False
                )
                buildMatrixTimeNs += monotonic_ns() - startTimeNs

            startTimeNs = monotonic_ns()

            idx = knuth_yao_redraw(bitbuf, P)
            drawTimeNs += monotonic_ns() - startTimeNs

            sampled_k = outcomes[idx]

            # Not a tail so we are done
            if not _is_tail_sentinel(sampled_k):
                break

            if sampled_k > 0:  # +inf
                direction = DIR_POS
                start_k = k_max + 1
                pos_k = pos_k_max + 1

            else:  # -inf
                direction = DIR_NEG
                start_k = k_max + 1
                neg_k = neg_k_max + 1
    else:
        while True:
            neg_k_max = 0
            pos_k_max = 0
            k_max = 0

            if symmetric and direction == DIR_BOTH and start_k == 0:
                sym_table = _get_symmetric_sampling_table(
                    r=r,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold
                )
                outcomes = sym_table.outcomes
                P = sym_table.probability_matrix
                k_max = sym_table.k_max
            elif symmetric:
                outcomes, probabilities, k_max = _build_discrete_gaussian_symmetrical(
                    r=r,
                    start_k=start_k,
                    direction=direction,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold
                )
            else:
                outcomes, probabilities, neg_k_max, pos_k_max = _build_discrete_gaussian_asymmetrical(
                    r=r,
                    pos_k=pos_k,
                    neg_k=neg_k,
                    direction=direction,
                    mass_threshold=mass_threshold,
                    distribution_scale=distribution_scale
                )

            if not (symmetric and direction == DIR_BOTH and start_k == 0):
                P = _build_probability_matrix_from_view(
                    probabilities,
                    max_bits=64,
                    validate=False
                )

            idx = knuth_yao_redraw(bitbuf, P)
            sampled_k = outcomes[idx]

            if not _is_tail_sentinel(sampled_k):
                break

            if sampled_k > 0:  # +inf
                direction = DIR_POS
                start_k = k_max + 1
                pos_k = pos_k_max + 1

            else:  # -inf
                direction = DIR_NEG
                start_k = k_max + 1
                neg_k = neg_k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    if timings:
        return (
            snapped_point,
            buildTimeNs / 1e9,
            buildMatrixTimeNs / 1e9,
            drawTimeNs / 1e9
        )
    else:
        return snapped_point
