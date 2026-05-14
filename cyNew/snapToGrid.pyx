import numpy as np
cimport numpy as cnp
from libc.math cimport floor, ceil, INFINITY
from libc.stdint cimport int8_t
from cyNew.BitStream cimport BitBuffer

from cyNew.knuthYao cimport _knuth_yao_redraw_fast, _get_rows_by_col
from cyNew.buildDiscreteGaussian cimport (
    _build_discrete_gaussian_symmetrical
)

from libcpp.vector cimport vector

ctypedef struct SymmetricSamplingTableView:
    double* outcomes
    Py_ssize_t outcomes_len
    vector[vector[int]]* rows_by_col
    int k_max
    bint ready


cdef enum:
    R_GRID = 1024
    R_CACHE_SIZE = 2 * R_GRID + 1
cache_sym_tables = [None] * R_CACHE_SIZE # Type is Symmetric sampling table
cdef bint symmetric_cache_ready = False
cache_tail_tables = {}
cdef SymmetricSamplingTableView[R_CACHE_SIZE] sym_cache_views

cdef enum:
    DIR_BOTH = 0
    DIR_POS = 1
    DIR_NEG = 2

DIRECTION_BOTH = DIR_BOTH
DIRECTION_POS = DIR_POS
DIRECTION_NEG = DIR_NEG

cdef class SymmetricSamplingTable:
    cdef cnp.float64_t[:] outcomes
    cdef vector[vector[int]] rows_by_col
    cdef int k_max





cdef class TailSamplingTable:
    cdef cnp.float64_t[:] outcomes
    cdef vector[vector[int]] rows_by_col
    cdef int k_max



cdef inline SymmetricSamplingTableView* _get_symmetric_sampling_table(
    int cache_key
) noexcept nogil:
    return &sym_cache_views[cache_key]



cdef inline bint _is_tail_sentinel(double value) noexcept nogil:
    return value == INFINITY or value == -INFINITY


cdef inline void _get_quantized_r_cache_slot(
    double r,
    double fx,
    double* r_quantized,
    int* cache_key
) noexcept nogil:
    cdef:
        double x
        int r_idx

    x = r * R_GRID

    if fx >= 0:
        r_idx = <int>floor(x)
    else:
        r_idx = <int>ceil(x)

    if r_idx < -R_GRID:
        r_idx = -R_GRID
    elif r_idx > R_GRID:
        r_idx = R_GRID

    r_quantized[0] = r_idx / <double>R_GRID
    cache_key[0] = r_idx + R_GRID


cpdef void clear_sampling_caches():
    global cache_sym_tables, cache_tail_tables, symmetric_cache_ready
    cache_tail_tables = {}
    symmetric_cache_ready = False

    cdef int i
    cache_sym_tables = [None] * R_CACHE_SIZE
    for i in range(R_CACHE_SIZE):
        sym_cache_views[i].ready = False



cdef inline TailSamplingTable _get_tail_sampling_table(
    double fx,
    double r,
    int start_k,
    int direction,
    double distribution_scale,
    double mass_threshold
):
    cdef int k_max
    cdef object cached
    cdef TailSamplingTable table
    cdef object outcomes_obj
    cdef object probabilities_obj
    cdef vector[vector[int]] get_rows_by_col
    cdef double r_quantized
    cdef int cache_key

    _get_quantized_r_cache_slot(r, fx, &r_quantized, &cache_key)

    cached = cache_tail_tables.get((r_quantized, start_k, direction))

    if cached is not None:
        return <TailSamplingTable>cached

    outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
        r=r,
        start_k=start_k,
        direction=direction,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    get_rows_by_col = _get_rows_by_col(
        probabilities_obj,
        max_bits=64
    )

    table = TailSamplingTable()
    table.outcomes = outcomes_obj
    table.rows_by_col = get_rows_by_col
    table.k_max = k_max
    cache_tail_tables[(r_quantized, start_k, direction)] = table

    return table

cdef inline double _finish_snapped_point_from_tail(
    double fx,
    int k,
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
        vector[vector[int]] rows_by_col
        int idx
        double sampled_k
        int direction

    direction = start_direction
    k = start_k

    while True:
        tail_table = _get_tail_sampling_table(
            fx=fx,
            r=r,
            start_k=k,
            direction=direction,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )
        outcomes = tail_table.outcomes
        rows_by_col = tail_table.rows_by_col
        idx = _knuth_yao_redraw_fast(bitbuf, rows_by_col)
        sampled_k = outcomes[idx]

        if not _is_tail_sentinel(sampled_k):
            return (m + sampled_k + gamma) * alpha

        if sampled_k > 0:
            direction = DIRECTION_POS
        else:
            direction = DIRECTION_NEG

        k = tail_table.k_max + 1

cpdef build_full_symmetric_cache(double distribution_scale, double mass_threshold):
    global symmetric_cache_ready
    if(symmetric_cache_ready):
        return
    
    _build_full_symmetric_cache(distribution_scale, mass_threshold)

    symmetric_cache_ready = True;


cdef void _build_full_symmetric_cache(double distribution_scale, double mass_threshold):
    cdef int i
    cdef double r_quantized
    cdef int k_max
    cdef object outcomes_obj
    cdef object probabilities_obj
    cdef SymmetricSamplingTable table
    cdef int cache_key
    cdef vector[vector[int]] get_rows_by_col
    for i in range(-R_GRID, R_GRID + 1):
        r_quantized = i / <double>R_GRID
        cache_key = i + R_GRID
        outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
            r=r_quantized,
            start_k=0,
            direction=DIRECTION_BOTH,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )

        get_rows_by_col = _get_rows_by_col(
            probabilities_obj,
            max_bits=64
        )

        table = SymmetricSamplingTable()
        table.outcomes = outcomes_obj
        table.rows_by_col = get_rows_by_col
        table.k_max = k_max
        cache_sym_tables[cache_key] = table

        sym_cache_views[cache_key].outcomes = &table.outcomes[0]
        sym_cache_views[cache_key].outcomes_len = table.outcomes.shape[0]
        sym_cache_views[cache_key].rows_by_col = &table.rows_by_col
        sym_cache_views[cache_key].k_max = k_max
        sym_cache_views[cache_key].ready = True




cdef class SnappedSamplerCython:
    cdef:
        double alpha
        double inv_alpha
        double distribution_scale
        double mass_threshold

    def __init__(self, n, alpha, sigma, mass_threshold=0.99):
        self.alpha = alpha
        self.inv_alpha = 1.0 / alpha
        self.distribution_scale = alpha / sigma
        self.mass_threshold = mass_threshold

    def sample_prebuiltCache(self, fx_values, double gamma_a=0.0, double gamma_b=0.0, Py_ssize_t start_index=0, BitBuffer bitbuffer=None):
        cdef:
            Py_ssize_t n = fx_values.shape[0]
            cnp.ndarray[cnp.float64_t, ndim=1] snapped = np.empty(n, dtype=np.float64)
            cnp.float64_t[:] fx_view = fx_values
            cnp.float64_t[:] snapped_view = snapped


        with nogil:
            _sample_prebuilt_cache_inner(
                fx_view,
                snapped_view,
                self.alpha,
                self.inv_alpha,
                self.distribution_scale,
                self.mass_threshold,
                gamma_a,
                gamma_b,
                start_index,
                bitbuffer,
            )

        return snapped

cdef void _sample_prebuilt_cache_inner(
    cnp.float64_t[:] fx_values,
    cnp.float64_t[:] snapped_view,
    double alpha,
    double inv_alpha,
    double distribution_scale,
    double mass_threshold,
    double gamma_a,
    double gamma_b,
    Py_ssize_t start_index,
    BitBuffer bitbuffer,
) noexcept nogil:
    cdef:
        Py_ssize_t n = fx_values.shape[0]
        Py_ssize_t i
        double gamma_i
        SymmetricSamplingTableView* sym_table
        double* outcomes_ptr
        vector[vector[int]]* rows_by_col_ptr
        int k_max
        int idx
        double sampled_k
        double scaled_fx, m, r
        int direction
        double r_quantized
        int cache_key



    gamma_i = gamma_a * start_index + gamma_b

    for i in range(n):
        scaled_fx = fx_values[i] * inv_alpha - gamma_i
        m = floor(scaled_fx + 0.5)
        r = scaled_fx - m
        _get_quantized_r_cache_slot(r, fx_values[i], &r_quantized, &cache_key)

        sym_table = _get_symmetric_sampling_table(cache_key)
        outcomes_ptr = sym_table[0].outcomes
        rows_by_col_ptr = sym_table[0].rows_by_col
        k_max = sym_table[0].k_max

        idx = _knuth_yao_redraw_fast(bitbuffer, rows_by_col_ptr[0])
        sampled_k = outcomes_ptr[idx]

        if _is_tail_sentinel(sampled_k):
            direction = DIR_POS if sampled_k > 0 else DIR_NEG
            with gil:
                snapped_view[i] = _finish_snapped_point_from_tail(
                    fx=fx_values[i],
                    k=k_max + 1,
                    m=m,
                    gamma=gamma_i,
                    alpha=alpha,
                    r=r_quantized,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuffer,
                )
        else:
            snapped_view[i] = (m + sampled_k + gamma_i) * alpha

        gamma_i += gamma_a


    

# cdef inline double _finish_snapped_point_from_tail(
#     double m,
#     double gamma,
#     double alpha,
#     double r,
#     double distribution_scale,
#     double mass_threshold,
#     int start_direction,
#     int start_k,
#     BitBuffer bitbuf
# ):
#     cdef:
#         TailSamplingTable tail_table
#         cnp.float64_t[:] outcomes
#         int8_t[:, :] P
#         int idx
#         double sampled_k
#         int direction

#     while True:
#         tail_table = _get_tail_sampling_table(
#             r=r,
#             start_k=start_k,
#             direction=start_direction,
#             distribution_scale=distribution_scale,
#             mass_threshold=mass_threshold
#         )
#         outcomes = tail_table.outcomes
#         P = tail_table.probability_matrix
#         idx = knuth_yao_redraw(bitbuf, P)
#         sampled_k = outcomes[idx]

#         if not _is_tail_sentinel(sampled_k):
#             return (m + sampled_k + gamma) * alpha

#         if sampled_k > 0:
#             direction = DIR_POS
#         else:
#             direction = DIR_NEG

#         start_direction = direction
#         start_k = tail_table.k_max + 1


# cdef inline double _sample_snapped_point_core(
#     double fx,
#     double alpha,
#     double inv_alpha,
#     double gamma,
#     double distribution_scale,
#     double mass_threshold,
#     BitBuffer bitbuf
# ):
#     cdef:
#         double m, r, scaled_fx

#         SymmetricSamplingTable sym_table
#         cnp.float64_t[:] outcomes
#         int8_t[:, :] P
#         int idx
#         int k_max
#         double sampled_k

#     scaled_fx = fx * inv_alpha - gamma
#     m = floor(scaled_fx + 0.5)
#     r = scaled_fx - m

#     sym_table = _get_symmetric_sampling_table(
#         r=r,
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )
#     outcomes = sym_table.outcomes
#     P = sym_table.probability_matrix
#     k_max = sym_table.k_max
#     idx = knuth_yao_redraw(bitbuf, P)
#     sampled_k = outcomes[idx]

#     if not _is_tail_sentinel(sampled_k):
#         return (m + sampled_k + gamma) * alpha

#     return _finish_snapped_point_from_tail(
#         m=m,
#         gamma=gamma,
#         alpha=alpha,
#         r=r,
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold,
#         start_direction=DIR_POS if sampled_k > 0 else DIR_NEG,
#         start_k=k_max + 1,
#         bitbuf=bitbuf
#     )

# # returns SST if cached, otherwise calcualtes, caches and returns the result
# cdef inline SymmetricSamplingTable _get_symmetric_sampling_table(
#     double r,
#     double distribution_scale,
#     double mass_threshold
# ):
#     cdef int slot = _get_r_cache_slot(r)
#     cdef int k_max
#     cdef object cached
#     cdef SymmetricSamplingTable table
#     cdef object outcomes_obj
#     cdef object probabilities_obj
#     cdef object matrix_obj

#     cached = cache_sym_tables[slot]

#     if cached is not None:
#         return <SymmetricSamplingTable>cached

#     outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
#         r=r,
#         start_k=0,
#         direction=DIRECTION_BOTH,
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )

#     matrix_obj = _build_probability_matrix_from_view(
#         probabilities_obj,
#         max_bits=64,
#         validate=False
#     )

#     table = SymmetricSamplingTable()
#     table.outcomes = outcomes_obj
#     table.probability_matrix = matrix_obj
#     table.k_max = k_max
#     cache_sym_tables[slot] = table

#     return table


# cdef inline TailSamplingTable _get_tail_sampling_table(
#     double r,
#     int start_k,
#     int direction,
#     double distribution_scale,
#     double mass_threshold
# ):
#     cdef tuple key = _get_tail_cache_key(r, start_k, direction)
#     cdef int k_max
#     cdef object cached
#     cdef TailSamplingTable table
#     cdef object outcomes_obj
#     cdef object probabilities_obj
#     cdef object matrix_obj

#     cached = cache_tail_tables.get(key)

#     if cached is not None:
#         return <TailSamplingTable>cached

#     outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
#         r=r,
#         start_k=start_k,
#         direction=direction,
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )

#     matrix_obj = _build_probability_matrix_from_view(
#         probabilities_obj,
#         max_bits=64,
#         validate=False
#     )

#     table = TailSamplingTable()
#     table.outcomes = outcomes_obj
#     table.probability_matrix = matrix_obj
#     table.k_max = k_max
#     cache_tail_tables[key] = table

#     return table


# cpdef sample_snapped_point(
#     double fx,
#     double alpha,
#     double gamma,
#     double sigma,
#     BitBuffer bitbuf,
#     bint symmetric=False,
#     bint verbose=False
# ):
#     cdef double distribution_scale
#     cdef double inv_alpha
#     cdef double mass_threshold = DEFAULT_MASS_THRESHOLD

#     if not symmetric:
#         raise ValueError("Asymmetrical snapped sampling is no longer supported")

#     distribution_scale = alpha / sigma
#     inv_alpha = 1.0 / alpha
#     _prepare_symmetric_cache(
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )

#     return _sample_snapped_point_core(
#         fx=fx,
#         alpha=alpha,
#         inv_alpha=inv_alpha,
#         gamma=gamma,
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold,
#         bitbuf=bitbuf
#     )


# cpdef sample_snapped_points_affine_gamma(
#     double[:] fx_values,
#     double alpha,
#     double sigma,
#     BitBuffer bitbuf,
#     double gamma_a=0.0,
#     double gamma_b=0.0,
#     Py_ssize_t start_index=0,
#     bint symmetric=False
# ):
#     cdef:
#         Py_ssize_t n = fx_values.shape[0]
#         cnp.ndarray[cnp.float64_t, ndim=1] snapped = np.empty(n, dtype=np.float64)
#         cnp.float64_t[:] snapped_view = snapped
#         Py_ssize_t i
#         double gamma_i
#         double distribution_scale
#         double inv_alpha
#         double mass_threshold = DEFAULT_MASS_THRESHOLD

#     if not symmetric:
#         raise ValueError("Asymmetrical snapped sampling is no longer supported")

#     distribution_scale = alpha / sigma
#     inv_alpha = 1.0 / alpha
#     _prepare_symmetric_cache(
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )

#     gamma_i = gamma_a * start_index + gamma_b
#     for i in range(n):
#         snapped_view[i] = _sample_snapped_point_core(
#             fx=fx_values[i],
#             alpha=alpha,
#             inv_alpha=inv_alpha,
#             gamma=gamma_i,
#             distribution_scale=distribution_scale,
#             mass_threshold=mass_threshold,
#             bitbuf=bitbuf
#         )
#         gamma_i += gamma_a

#     return snapped


# cpdef void fill_snapped_points_affine_gamma(
#     double[:] fx_values,
#     double[:] snapped_out,
#     double alpha,
#     double sigma,
#     BitBuffer bitbuf,
#     double gamma_a=0.0,
#     double gamma_b=0.0,
#     Py_ssize_t start_index=0,
#     bint symmetric=False
# ):
#     cdef:
#         Py_ssize_t n = fx_values.shape[0]
#         Py_ssize_t i
#         double gamma_i
#         double distribution_scale
#         double inv_alpha
#         double mass_threshold = DEFAULT_MASS_THRESHOLD

#     if not symmetric:
#         raise ValueError("Asymmetrical snapped sampling is no longer supported")

#     distribution_scale = alpha / sigma
#     inv_alpha = 1.0 / alpha
#     _prepare_symmetric_cache(
#         distribution_scale=distribution_scale,
#         mass_threshold=mass_threshold
#     )

#     gamma_i = gamma_a * start_index + gamma_b
#     for i in range(n):
#         snapped_out[i] = _sample_snapped_point_core(
#             fx=fx_values[i],
#             alpha=alpha,
#             inv_alpha=inv_alpha,
#             gamma=gamma_i,
#             distribution_scale=distribution_scale,
#             mass_threshold=mass_threshold,
#             bitbuf=bitbuf
#         )
#         gamma_i += gamma_a
