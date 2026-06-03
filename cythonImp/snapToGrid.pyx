# cython: language_level=3
# distutils: extra_compile_args = /openmp

from cpython.ref cimport PyObject
from cython.parallel cimport prange

import numpy as np
cimport numpy as cnp
from libc.math cimport floor, ceil, INFINITY
from libc.stdint cimport int8_t, uint64_t
from cythonImp.BitStream cimport BitBuffer
from libcpp.unordered_map cimport unordered_map
from cython.operator cimport dereference as deref

from libc.stdlib cimport malloc, free
cdef extern from "<mutex>" namespace "std" nogil:
    cdef cppclass mutex:
        mutex() except +
        void lock() noexcept
        void unlock() noexcept

from cythonImp.knuthYao cimport _knuth_yao_redraw_fast, _get_rows_by_col
from cythonImp.buildDiscreteGaussian cimport (
    _build_discrete_gaussian_symmetrical
)

from libcpp.vector cimport vector

ctypedef struct SymmetricSamplingTableView:
    double* outcomes
    Py_ssize_t outcomes_len
    vector[vector[int]]* rows_by_col
    int k_max
    bint ready

ctypedef struct TailSamplingTableView:
    double* outcomes
    Py_ssize_t outcomes_len
    vector[vector[int]]* rows_by_col
    int k_max
    bint ready


cdef enum:
    R_GRID = 512
    R_MIN = -R_GRID // 2
    R_MAX = R_GRID // 2
    R_CACHE_SIZE = R_MAX - R_MIN + 1

cache_sym_tables = [None] * R_CACHE_SIZE # Type is Symmetric sampling table
cdef bint symmetric_cache_ready = False
cdef SymmetricSamplingTableView[R_CACHE_SIZE] sym_cache_views

cdef list tail_table_owners = []
cdef vector[TailSamplingTableView*] tail_cache_views
cdef unordered_map[uint64_t, Py_ssize_t] tail_cache_index # maps cache key to tail_cache_views
cdef mutex tail_cache_mutex

cdef enum:
    DIR_BOTH = 0
    DIR_POS = 1
    DIR_NEG = 2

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


cdef inline uint64_t _tail_cache_key(
    int cache_key,
    int start_k,
    int direction
) noexcept nogil:
    return (
        (<uint64_t>cache_key << 32)
        | (<uint64_t>start_k << 2)
        | <uint64_t>direction
    )


cdef inline TailSamplingTableView* _try_get_tail_sampling_table_view_cached(
    double fx,
    double r,
    int start_k,
    int direction
) noexcept nogil:
    cdef:
        double r_quantized
        int cache_key
        uint64_t key
        unordered_map[uint64_t, Py_ssize_t].iterator it
        TailSamplingTableView* view = NULL

    _get_quantized_r_cache_slot(r, fx, &r_quantized, &cache_key)
    key = _tail_cache_key(cache_key, start_k, direction)

    tail_cache_mutex.lock()
    it = tail_cache_index.find(key)
    if it != tail_cache_index.end():
        view = tail_cache_views[deref(it).second]
    tail_cache_mutex.unlock()

    return view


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

    if r_idx < R_MIN:
        r_idx = R_MIN
    elif r_idx > R_MAX:
        r_idx = R_MAX

    r_quantized[0] = r_idx / <double>R_GRID
    cache_key[0] = r_idx - R_MIN


cpdef void clear_sampling_caches():
    global cache_sym_tables, symmetric_cache_ready

    cdef int i
    cdef Py_ssize_t j

    tail_cache_mutex.lock()
    for j in range(tail_cache_views.size()):
        if tail_cache_views[j] != NULL:
            free(tail_cache_views[j])

    tail_table_owners.clear()
    tail_cache_views.clear()
    tail_cache_index.clear()
    tail_cache_mutex.unlock()

    symmetric_cache_ready = False
    cache_sym_tables = [None] * R_CACHE_SIZE

    for i in range(R_CACHE_SIZE):
        sym_cache_views[i].ready = False



cdef TailSamplingTableView* _get_or_build_tail_sampling_table_view(
    double fx,
    double r,
    int start_k,
    int direction,
    double distribution_scale,
    double mass_threshold
):
    cdef:
        int k_max
        TailSamplingTable table
        TailSamplingTableView* view
        object outcomes_obj
        object probabilities_obj
        vector[vector[int]] get_rows_by_col
        double r_quantized
        int cache_key
        uint64_t key
        unordered_map[uint64_t, Py_ssize_t].iterator it
        Py_ssize_t owner_idx

    _get_quantized_r_cache_slot(r, fx, &r_quantized, &cache_key)
    key = _tail_cache_key(cache_key, start_k, direction)

    # First check under lock. Another thread may already have built it.
    tail_cache_mutex.lock()
    it = tail_cache_index.find(key)
    if it != tail_cache_index.end():
        view = tail_cache_views[deref(it).second]
        tail_cache_mutex.unlock()
        return view
    tail_cache_mutex.unlock()

    # Build without holding the C++ cache lock.
    # This part requires the GIL.
    outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
        r=r_quantized,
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

    # Allocate stable C view.
    view = <TailSamplingTableView*>malloc(sizeof(TailSamplingTableView))
    if view == NULL:
        raise MemoryError()

    view.outcomes = &table.outcomes[0]
    view.outcomes_len = table.outcomes.shape[0]
    view.rows_by_col = &table.rows_by_col
    view.k_max = k_max
    view.ready = True

    # Insert under lock.
    # Recheck because another thread may have built the same key while we were building.
    tail_cache_mutex.lock()
    it = tail_cache_index.find(key)
    if it != tail_cache_index.end():
        tail_cache_mutex.unlock()
        free(view)
        return tail_cache_views[deref(it).second]

    owner_idx = len(tail_table_owners)
    tail_table_owners.append(table)
    tail_cache_views.push_back(view)
    tail_cache_index[key] = owner_idx
    tail_cache_mutex.unlock()

    return view


cdef int _finish_snapped_point_from_tail_cached_only(
    double fx,
    int k,
    double m,
    double gamma,
    double alpha,
    double r,
    int start_direction,
    int start_k,
    BitBuffer bitbuf,
    double* result
) noexcept nogil:
    cdef:
        TailSamplingTableView* tail_view
        int idx
        double sampled_k
        int direction

    direction = start_direction
    k = start_k

    while True:
        tail_view = _try_get_tail_sampling_table_view_cached(
            fx=fx,
            r=r,
            start_k=k,
            direction=direction
        )

        if tail_view == NULL:
            return 0

        idx = _knuth_yao_redraw_fast(bitbuf, tail_view.rows_by_col[0])
        sampled_k = tail_view.outcomes[idx]

        if not _is_tail_sentinel(sampled_k):
            result[0] = (m + sampled_k + gamma) * alpha
            return 1

        if sampled_k > 0:
            direction = DIR_POS
        else:
            direction = DIR_NEG

        k = tail_view.k_max + 1



cdef double _finish_snapped_point_from_tail(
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
        TailSamplingTableView* tail_view
        int idx
        double sampled_k
        int direction

    direction = start_direction
    k = start_k

    while True:
        tail_view = _get_or_build_tail_sampling_table_view(
            fx=fx,
            r=r,
            start_k=k,
            direction=direction,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
        )

        idx = _knuth_yao_redraw_fast(bitbuf, tail_view.rows_by_col[0])
        sampled_k = tail_view.outcomes[idx]

        if not _is_tail_sentinel(sampled_k):
            return (m + sampled_k + gamma) * alpha

        if sampled_k > 0:
            direction = DIR_POS
        else:
            direction = DIR_NEG

        k = tail_view.k_max + 1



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
    for i in range(R_MIN, R_MAX + 1):
        r_quantized = i / <double>R_GRID
        cache_key = i - R_MIN
        outcomes_obj, probabilities_obj, k_max = _build_discrete_gaussian_symmetrical(
            r=r_quantized,
            start_k=0,
            direction=DIR_BOTH,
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


cdef void _sample_prebuilt_cache_range(
    cnp.float64_t[:] fx_values,
    cnp.float64_t[:] snapped_view,
    Py_ssize_t lo,
    Py_ssize_t hi,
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
        double tail_result
        int tail_success

    gamma_i = gamma_a * (start_index + lo) + gamma_b

    for i in range(lo, hi):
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

            tail_success = _finish_snapped_point_from_tail_cached_only(
                fx=fx_values[i],
                k=k_max + 1,
                m=m,
                gamma=gamma_i,
                alpha=alpha,
                r=r_quantized,
                start_direction=direction,
                start_k=k_max + 1,
                bitbuf=bitbuffer,
                result=&tail_result,
            )

            if tail_success:
                snapped_view[i] = tail_result
            else:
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

    def sample_prebuiltCache_parallel(
        self,
        fx_values,
        double gamma_a=0.0,
        double gamma_b=0.0,
        Py_ssize_t start_index=0,
        object bitbuffers=None,
        int worker_count=1,
    ):
        cdef:
            Py_ssize_t n = fx_values.shape[0]
            Py_ssize_t chunk_size
            Py_ssize_t lo
            Py_ssize_t hi
            int worker_id
            PyObject** bitbuffers_c = NULL
            cnp.ndarray[cnp.float64_t, ndim=1] snapped = np.empty(
                n,
                dtype=np.float64,
            )
            cnp.float64_t[:] fx_view = fx_values
            cnp.float64_t[:] snapped_view = snapped

        if worker_count <= 1:
            if bitbuffers is None or len(bitbuffers) < 1:
                raise ValueError("bitbuffers must contain one BitBuffer")

            return self.sample_prebuiltCache(
                fx_values=fx_values,
                gamma_a=gamma_a,
                gamma_b=gamma_b,
                start_index=start_index,
                bitbuffer=<BitBuffer>bitbuffers[0],
            )

        if bitbuffers is None or len(bitbuffers) < worker_count:
            raise ValueError("bitbuffers must contain one BitBuffer per worker")

        bitbuffers_c = <PyObject**>malloc(worker_count * sizeof(PyObject*))
        if bitbuffers_c == NULL:
            raise MemoryError()

        try:
            for worker_id in range(worker_count):
                bitbuffers_c[worker_id] = <PyObject*>bitbuffers[worker_id]

            chunk_size = (n + worker_count - 1) // worker_count

            with nogil:
                for worker_id in prange(
                    worker_count,
                    schedule="static",
                    num_threads=worker_count,
                ):
                    lo = worker_id * chunk_size

                    if lo < n:
                        hi = lo + chunk_size
                        if hi > n:
                            hi = n

                        _sample_prebuilt_cache_range(
                            fx_view,
                            snapped_view,
                            lo,
                            hi,
                            self.alpha,
                            self.inv_alpha,
                            self.distribution_scale,
                            self.mass_threshold,
                            gamma_a,
                            gamma_b,
                            start_index,
                            <BitBuffer>bitbuffers_c[worker_id],
                        )
        finally:
            free(bitbuffers_c)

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
        double tail_result
        int tail_success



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

            tail_success = _finish_snapped_point_from_tail_cached_only(
                fx=fx_values[i],
                k=k_max + 1,
                m=m,
                gamma=gamma_i,
                alpha=alpha,
                r=r_quantized,
                start_direction=direction,
                start_k=k_max + 1,
                bitbuf=bitbuffer,
                result=&tail_result
            )

            if tail_success:
                snapped_view[i] = tail_result
            else:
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