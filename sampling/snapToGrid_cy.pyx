import numpy as np
cimport numpy as cnp
from libc.math cimport floor, INFINITY
from libc.stdint cimport int8_t
from sampling.BitStream_cy cimport BitBuffer

from sampling.knuthYao_cy cimport knuth_yao_redraw
from sampling.buildDiscreteGaussian_cy cimport (
    DIR_BOTH,
    DIR_NEG,
    DIR_POS,
    _build_discrete_gaussian_symmetrical
)
from sampling.knuthYao_cy cimport _build_probability_matrix_from_view

cdef int R_GRID = 1024 # Amount of bins for prob distributions based on r (only in symmetric case)
cdef double DEFAULT_MASS_THRESHOLD = 0.99
cache_sym_tables = [None] * (2 * R_GRID + 1) # Type is Symmetric sampling table
cache_tail_tables = {}
cache_sym_distribution_scale = None
cache_sym_mass_threshold = None


cdef class SymmetricSamplingTable:
    cdef cnp.float64_t[:] outcomes
    cdef int8_t[:, :] probability_matrix
    cdef int k_max


cdef class TailSamplingTable:
    cdef cnp.float64_t[:] outcomes
    cdef int8_t[:, :] probability_matrix
    cdef int k_max


cdef inline bint _is_tail_sentinel(double value):
    return value == INFINITY or value == -INFINITY


cdef inline int _get_r_cache_slot(double r):
    cdef int r_idx = <int>(r * R_GRID + 0.5)
    if r_idx < -R_GRID:
        r_idx = -R_GRID
    elif r_idx > R_GRID:
        r_idx = R_GRID
    return r_idx + R_GRID


cdef inline void _prepare_symmetric_cache(
    double distribution_scale,
    double mass_threshold
):
    global cache_sym_distribution_scale, cache_sym_mass_threshold
    global cache_sym_tables, cache_tail_tables

    if (
        cache_sym_distribution_scale != distribution_scale
        or cache_sym_mass_threshold != mass_threshold
    ):
        cache_sym_tables = [None] * (2 * R_GRID + 1)
        cache_tail_tables = {}
        cache_sym_distribution_scale = distribution_scale
        cache_sym_mass_threshold = mass_threshold


cdef inline tuple _get_tail_cache_key(
    double r,
    int start_k,
    int direction
):
    return (_get_r_cache_slot(r), start_k, direction)


cdef inline double _finish_snapped_point_from_tail(
    double m,
    double gamma,
    double alpha,
    double r,
    double distribution_scale,
    double mass_threshold,
    int start_direction,
    int start_k,
    BitBuffer bitbuf
):
    cdef:
        TailSamplingTable tail_table
        cnp.float64_t[:] outcomes
        int8_t[:, :] P
        int idx
        double sampled_k
        int direction

    while True:
        tail_table = _get_tail_sampling_table(
            r=r,
            start_k=start_k,
            direction=start_direction,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )
        outcomes = tail_table.outcomes
        P = tail_table.probability_matrix
        idx = knuth_yao_redraw(bitbuf, P)
        sampled_k = outcomes[idx]

        if not _is_tail_sentinel(sampled_k):
            return (m + sampled_k + gamma) * alpha

        if sampled_k > 0:
            direction = DIR_POS
        else:
            direction = DIR_NEG

        start_direction = direction
        start_k = tail_table.k_max + 1


cdef inline double _sample_snapped_point_core(
    double fx,
    double alpha,
    double inv_alpha,
    double gamma,
    double distribution_scale,
    double mass_threshold,
    BitBuffer bitbuf
):
    cdef:
        double m, r, scaled_fx

        SymmetricSamplingTable sym_table
        cnp.float64_t[:] outcomes
        int8_t[:, :] P
        int idx
        int k_max
        double sampled_k

    scaled_fx = fx * inv_alpha - gamma
    m = floor(scaled_fx + 0.5)
    r = scaled_fx - m

    sym_table = _get_symmetric_sampling_table(
        r=r,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )
    outcomes = sym_table.outcomes
    P = sym_table.probability_matrix
    k_max = sym_table.k_max
    idx = knuth_yao_redraw(bitbuf, P)
    sampled_k = outcomes[idx]

    if not _is_tail_sentinel(sampled_k):
        return (m + sampled_k + gamma) * alpha

    return _finish_snapped_point_from_tail(
        m=m,
        gamma=gamma,
        alpha=alpha,
        r=r,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        start_direction=DIR_POS if sampled_k > 0 else DIR_NEG,
        start_k=k_max + 1,
        bitbuf=bitbuf
    )

# returns SST if cached, otherwise calcualtes, caches and returns the result
cdef inline SymmetricSamplingTable _get_symmetric_sampling_table(
    double r,
    double distribution_scale,
    double mass_threshold
):
    cdef int slot = _get_r_cache_slot(r)
    cdef int k_max
    cdef object cached
    cdef SymmetricSamplingTable table
    cdef object outcomes_obj
    cdef object probabilities_obj
    cdef object matrix_obj

    cached = cache_sym_tables[slot]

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
    cache_sym_tables[slot] = table

    return table


cdef inline TailSamplingTable _get_tail_sampling_table(
    double r,
    int start_k,
    int direction,
    double distribution_scale,
    double mass_threshold
):
    cdef tuple key = _get_tail_cache_key(r, start_k, direction)
    cdef int k_max
    cdef object cached
    cdef TailSamplingTable table
    cdef object outcomes_obj
    cdef object probabilities_obj
    cdef object matrix_obj

    cached = cache_tail_tables.get(key)

    if cached is not None:
        return <TailSamplingTable>cached

    outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
        r=r,
        start_k=start_k,
        direction=direction,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    matrix_obj = _build_probability_matrix_from_view(
        probabilities_obj,
        max_bits=64,
        validate=False
    )

    table = TailSamplingTable()
    table.outcomes = outcomes_obj
    table.probability_matrix = matrix_obj
    table.k_max = k_max
    cache_tail_tables[key] = table

    return table


cpdef sample_snapped_point(
    double fx,
    double alpha,
    double gamma,
    double sigma,
    BitBuffer bitbuf,
    bint symmetric=False,
    bint verbose=False
):
    cdef double distribution_scale
    cdef double inv_alpha
    cdef double mass_threshold = DEFAULT_MASS_THRESHOLD

    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha
    _prepare_symmetric_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    return _sample_snapped_point_core(
        fx=fx,
        alpha=alpha,
        inv_alpha=inv_alpha,
        gamma=gamma,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        bitbuf=bitbuf
    )


cpdef sample_snapped_points_affine_gamma(
    double[:] fx_values,
    double alpha,
    double sigma,
    BitBuffer bitbuf,
    double gamma_a=0.0,
    double gamma_b=0.0,
    Py_ssize_t start_index=0,
    bint symmetric=False
):
    cdef:
        Py_ssize_t n = fx_values.shape[0]
        cnp.ndarray[cnp.float64_t, ndim=1] snapped = np.empty(n, dtype=np.float64)
        cnp.float64_t[:] snapped_view = snapped
        Py_ssize_t i
        double gamma_i
        double distribution_scale
        double inv_alpha
        double mass_threshold = DEFAULT_MASS_THRESHOLD

    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha
    _prepare_symmetric_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    gamma_i = gamma_a * start_index + gamma_b
    for i in range(n):
        snapped_view[i] = _sample_snapped_point_core(
            fx=fx_values[i],
            alpha=alpha,
            inv_alpha=inv_alpha,
            gamma=gamma_i,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
            bitbuf=bitbuf
        )
        gamma_i += gamma_a

    return snapped


cpdef void fill_snapped_points_affine_gamma(
    double[:] fx_values,
    double[:] snapped_out,
    double alpha,
    double sigma,
    BitBuffer bitbuf,
    double gamma_a=0.0,
    double gamma_b=0.0,
    Py_ssize_t start_index=0,
    bint symmetric=False
):
    cdef:
        Py_ssize_t n = fx_values.shape[0]
        Py_ssize_t i
        double gamma_i
        double distribution_scale
        double inv_alpha
        double mass_threshold = DEFAULT_MASS_THRESHOLD

    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha
    _prepare_symmetric_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    gamma_i = gamma_a * start_index + gamma_b
    for i in range(n):
        snapped_out[i] = _sample_snapped_point_core(
            fx=fx_values[i],
            alpha=alpha,
            inv_alpha=inv_alpha,
            gamma=gamma_i,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
            bitbuf=bitbuf
        )
        gamma_i += gamma_a
