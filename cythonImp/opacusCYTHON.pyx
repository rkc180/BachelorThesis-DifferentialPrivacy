# cython: language_level=3

import numpy as np
cimport numpy as cnp
import torchcsprng as csprng

from cythonImp.BitStream cimport BitBuffer
from cythonImp.BitStream import BitBuffer as BitBufferClass
from cythonImp.snapToGrid import build_full_symmetric_cache, SnappedSamplerCython

cdef unsigned long long total_sampled_values = 0

cnp.import_array()

cdef dict _MAIN_CACHE = {}
cdef dict _WORKER_CACHE = {}


cpdef void clear_parallel_caches():
    global total_sampled_values
    _MAIN_CACHE.clear()
    _WORKER_CACHE.clear()
    total_sampled_values = 0


cdef tuple _get_worker_sampler_and_bitbuffer(
    int worker_id,
    Py_ssize_t n,
    double alpha,
    double sigma,
    double mass_threshold,
    Py_ssize_t words_per_batch,
    bint use_gpu_bitbuffer,
):
    cdef tuple key = (
        worker_id,
        words_per_batch,
        bool(use_gpu_bitbuffer),
        n,
        alpha,
        sigma,
        mass_threshold,
    )
    cdef object cached = _WORKER_CACHE.get(key)
    cdef object generator
    cdef BitBuffer bit_buffer
    cdef object sampler

    if cached is not None:
        return cached

    generator = csprng.create_random_device_generator("/dev/urandom")

    bit_buffer = BitBufferClass(
        generator,
        words_per_batch=words_per_batch,
        use_gpu=use_gpu_bitbuffer,
    )

    sampler = SnappedSamplerCython(
        n=n,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
    )

    cached = (sampler, bit_buffer)
    _WORKER_CACHE[key] = cached
    return cached


cdef cnp.ndarray[cnp.float64_t, ndim=1] _compute_parallel(
    cnp.ndarray[cnp.float64_t, ndim=1] fx_values,
    object snapped_noise_params,
    Py_ssize_t start_index,
    double sigma,
):
    cdef int worker_count = <int>snapped_noise_params.cpu_parallel_workers
    cdef Py_ssize_t total_numel = fx_values.shape[0]
    cdef double alpha = <double>snapped_noise_params.alpha
    cdef double mass_threshold = <double>snapped_noise_params.mass_threshold
    cdef Py_ssize_t words_per_batch = <Py_ssize_t>snapped_noise_params.words_per_batch
    cdef bint use_gpu_bitbuffer = <bint>snapped_noise_params.use_gpu_bitbuffer
    cdef double distribution_scale = alpha / sigma

    build_full_symmetric_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
    )


    sampler, bitbuffers = _get_parallel_sampler_and_bitbuffers(
        worker_count=worker_count,
        n=total_numel,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
        words_per_batch=words_per_batch,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
    )
       
    return sampler.sample_prebuiltCache_parallel(
        fx_values=fx_values,
        gamma_a=snapped_noise_params.gamma_a,
        gamma_b=snapped_noise_params.gamma_b,
        start_index=start_index,
        bitbuffers=bitbuffers,
        worker_count=worker_count,
    )

cdef tuple _get_main_sampler_and_bitbuffer(
    object generator,
    bint use_gpu_bitbuffer,
    Py_ssize_t n,
    double alpha,
    double sigma,
    double mass_threshold,
    Py_ssize_t words_per_batch,
):
    cdef tuple key = (
        id(generator) if generator is not None else 0,
        bool(use_gpu_bitbuffer),
        words_per_batch,
        n,
        alpha,
        sigma,
        mass_threshold,
    )
    cdef object cached = _MAIN_CACHE.get(key)
    cdef BitBuffer bit_buffer
    cdef object sampler

    if cached is not None:
        return cached

    bit_buffer = BitBufferClass(
        generator,
        words_per_batch=words_per_batch,
        use_gpu=use_gpu_bitbuffer,
    )

    sampler = SnappedSamplerCython(
        n=n,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
    )

    cached = (sampler, bit_buffer)
    _MAIN_CACHE[key] = cached
    return cached


cdef cnp.ndarray[cnp.float64_t, ndim=1] _compute_sequential(
    object generator,
    bint use_gpu_bitbuffer,
    cnp.ndarray[cnp.float64_t, ndim=1] fx_values,
    object snapped_noise_params,
    Py_ssize_t start_index,
    double sigma,
):
    cdef double alpha = <double>snapped_noise_params.alpha
    cdef double mass_threshold = <double>snapped_noise_params.mass_threshold
    cdef Py_ssize_t words_per_batch = <Py_ssize_t>snapped_noise_params.words_per_batch
    cdef object sampler
    cdef BitBuffer bit_buffer

    build_full_symmetric_cache(
        distribution_scale=alpha / sigma,
        mass_threshold=mass_threshold,
    )

    sampler, bit_buffer = _get_main_sampler_and_bitbuffer(
        generator,
        use_gpu_bitbuffer,
        fx_values.shape[0],
        alpha,
        sigma,
        mass_threshold,
        words_per_batch,
    )

    return sampler.sample_prebuiltCache(
        fx_values=fx_values,
        gamma_a=<double>snapped_noise_params.gamma_a,
        gamma_b=<double>snapped_noise_params.gamma_b,
        start_index=start_index,
        bitbuffer=bit_buffer,
    )







def _get_parallel_sampler_and_bitbuffers(
    *,
    worker_count,
    n,
    alpha,
    sigma,
    mass_threshold,
    words_per_batch,
    use_gpu_bitbuffer,
):
    key = (
        worker_count,
        words_per_batch,
        use_gpu_bitbuffer,
        n,
        alpha,
        sigma,
        mass_threshold,
    )

    cached = _WORKER_CACHE.get(key)
    if cached is not None:
        return cached

    bitbuffers = tuple(
        BitBufferClass(
            csprng.create_random_device_generator("/dev/urandom"),
            words_per_batch=words_per_batch,
            use_gpu=use_gpu_bitbuffer,
        )
        for _ in range(worker_count)
    )

    sampler = SnappedSamplerCython (
        n=n,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
    )

    cached = (sampler, bitbuffers)
    _WORKER_CACHE[key] = cached
    return cached



def parallel_compute_snapped_points(
    *,
    object generator,
    bint use_gpu_bitbuffer,
    cnp.ndarray[cnp.float64_t, ndim=1] fx_values,
    object snapped_noise_params,
    Py_ssize_t start_index,
    double sigma,
):
    global total_sampled_values
    cdef int worker_count = <int>snapped_noise_params.cpu_parallel_workers
    cdef Py_ssize_t total_numel = fx_values.shape[0]
    cdef bint use_parallel = (
        worker_count > 1
        and total_numel >= worker_count * 4096
    )

    total_sampled_values += total_numel


    if use_parallel:
        return _compute_parallel(
            fx_values,
            snapped_noise_params,
            start_index,
            sigma,
        )

    return _compute_sequential(
        generator,
        use_gpu_bitbuffer,
        fx_values,
        snapped_noise_params,
        start_index,
        sigma,
    )


def get_total_samples():
    return total_sampled_values


def get_cached_bitbuffer_bits_used():
    total = 0
    per_buffer = []

    for cached in _MAIN_CACHE.values():
        bit_buffer = cached[1]
        used = bit_buffer.get_bits_used()
        per_buffer.append(used)
        total += used

    for cached in _WORKER_CACHE.values():
        buffers = cached[1]

        if isinstance(buffers, tuple):
            for bit_buffer in buffers:
                used = bit_buffer.get_bits_used()
                per_buffer.append(used)
                total += used
        else:
            used = buffers.get_bits_used()
            per_buffer.append(used)
            total += used

    return total, per_buffer
