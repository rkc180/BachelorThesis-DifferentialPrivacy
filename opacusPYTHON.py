from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import shutil

import numpy as np
import torch
import torchcsprng as csprng

from pythonImp.snapToGridPreBuiltCache import (
    SnappedSampler,
    build_and_save_symmetric_cache,
    build_and_save_tail_cache,
    load_tail_cache,
    load_symmetric_cache,
)

from pythonImp.BitBuffer import UnpackedBitBuffer


_CPU_POOL_CACHE: dict[
    tuple[int, float, float],
    ProcessPoolExecutor,
] = {}

SNAPPED_CACHE_DIR = ".snapped_sampler_cache"

# This stores the sampler and bit buffer used in the sequential/main-process path.
_MAIN_CACHE: dict[
    tuple[int, bool, int, int, float, float, float],
    tuple[SnappedSampler, UnpackedBitBuffer],
] = {}

_WORKER_CACHE: dict[
    tuple[int, int, bool, int, float, float, float],
    tuple[SnappedSampler, UnpackedBitBuffer],
] = {}


_TOTAL_SAMPLED_VALUES = 0
_TOTAL_BITS_USED = 0



def shutdown_cpu_pools():
    global _TOTAL_SAMPLED_VALUES, _TOTAL_BITS_USED

    for pool in _CPU_POOL_CACHE.values():
        pool.shutdown(wait=True, cancel_futures=True)

    _CPU_POOL_CACHE.clear()
    _MAIN_CACHE.clear()
    _WORKER_CACHE.clear()

    _TOTAL_SAMPLED_VALUES = 0
    _TOTAL_BITS_USED = 0

    shutil.rmtree(SNAPPED_CACHE_DIR, ignore_errors=True)

def get_total_samples():
    return _TOTAL_SAMPLED_VALUES


def get_cached_bitbuffer_bits_used():
    return _TOTAL_BITS_USED, []


def _init_worker_both_caches(distribution_scale: float, mass_threshold: float) -> None:
    load_symmetric_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
    )
    load_tail_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        max_tail_layers=1,
    )


def _get_cpu_pool(
    worker_count: int,
    distribution_scale: float,
    mass_threshold: float,
) -> ProcessPoolExecutor:
    pool_key = (
        worker_count,
        float(distribution_scale),
        float(mass_threshold),
    )

    pool = _CPU_POOL_CACHE.get(pool_key)

    if pool is None:
        pool = ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_worker_both_caches,
            initargs=(float(distribution_scale), float(mass_threshold)),
        )
        _CPU_POOL_CACHE[pool_key] = pool

    return pool



def _get_worker_sampler_and_bitbuffer(
    *,
    worker_id: int,
    n: int,
    alpha: float,
    sigma: float,
    mass_threshold: float,
    words_per_batch: int,
    use_gpu_bitbuffer: bool,
) -> tuple[SnappedSampler, UnpackedBitBuffer]: 
    key = (words_per_batch, use_gpu_bitbuffer, n, alpha, sigma, mass_threshold) # worker_id,

    cached = _WORKER_CACHE.get(key)

    if cached is not None:
        return cached

    generator = csprng.create_random_device_generator("/dev/urandom")

    bit_buffer = UnpackedBitBuffer(
        generator,
        words_per_batch=words_per_batch,
        use_gpu=use_gpu_bitbuffer,
    )

    sampler = SnappedSampler(
        n=n,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
    )

    cached = (sampler, bit_buffer)
    _WORKER_CACHE[key] = cached

    return cached



def _sample_chunk(
    *,
    worker_id: int,
    chunk_start: int,
    fx_chunk: np.ndarray,
    alpha: float,
    sigma: float,
    mass_threshold: float,
    gamma_a: float,
    gamma_b: float,
    start_index: int,
    words_per_batch: int,
    use_gpu_bitbuffer: bool,
) -> tuple[int, np.ndarray]:
    


    sampler, bit_buffer = _get_worker_sampler_and_bitbuffer(
        worker_id=worker_id,
        n=fx_chunk.shape[0],
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
        words_per_batch=words_per_batch,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
    )

    bits_before = bit_buffer.get_bits_used()

    snapped_chunk = sampler.sample_prebuiltCache(
        fx_values=fx_chunk,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        start_index=start_index,
        bitbuffer=bit_buffer,
    )

    bits_used = bit_buffer.get_bits_used() - bits_before

    return chunk_start, snapped_chunk.copy(), bits_used


def _compute_parallel(
    *,
    fx_values: np.ndarray,
    snapped_noise_params,
    start_index: int,
    sigma: float,
) -> np.ndarray:
    worker_count = snapped_noise_params.cpu_parallel_workers
    total_numel = fx_values.shape[0]
    chunk_size = (total_numel + worker_count - 1) // worker_count

    distribution_scale = snapped_noise_params.alpha / sigma

    build_and_save_symmetric_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=snapped_noise_params.mass_threshold,
    )

    build_and_save_tail_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=snapped_noise_params.mass_threshold,
        max_tail_layers=1,
    )

    pool = _get_cpu_pool(
        worker_count=worker_count,
        distribution_scale=distribution_scale,
        mass_threshold=snapped_noise_params.mass_threshold,
    )
    futures = []

    for worker_id in range(worker_count):
        chunk_start = worker_id * chunk_size

        if chunk_start >= total_numel:
            break

        chunk_end = min(chunk_start + chunk_size, total_numel)

        futures.append(
            pool.submit(
                _sample_chunk,
                worker_id=worker_id,
                chunk_start=chunk_start,
                fx_chunk=fx_values[chunk_start:chunk_end],
                alpha=snapped_noise_params.alpha,
                sigma=sigma,
                mass_threshold=snapped_noise_params.mass_threshold,
                gamma_a=snapped_noise_params.gamma_a,
                gamma_b=snapped_noise_params.gamma_b,
                start_index=start_index + chunk_start,
                words_per_batch=snapped_noise_params.words_per_batch,
                use_gpu_bitbuffer=snapped_noise_params.use_gpu_bitbuffer,
            )
        )

    snapped_out = np.empty_like(fx_values, dtype=np.float64)

    # for future in futures:
    #     chunk_start, snapped_chunk = future.result()
    #     chunk_end = chunk_start + snapped_chunk.shape[0]
    #     snapped_out[chunk_start:chunk_end] = snapped_chunk

    global _TOTAL_BITS_USED
    for future in futures:
        chunk_start, snapped_chunk, bits_used = future.result()
        chunk_end = chunk_start + snapped_chunk.shape[0]
        snapped_out[chunk_start:chunk_end] = snapped_chunk
        _TOTAL_BITS_USED += bits_used

    return snapped_out





def _get_main_sampler_and_bitbuffer(
    *,
    generator,
    use_gpu_bitbuffer: bool,
    n: int,
    alpha: float,
    sigma: float,
    mass_threshold: float,
    words_per_batch: int,
) -> tuple[SnappedSampler, UnpackedBitBuffer]:
    key = (
        id(generator) if generator is not None else 0,
        use_gpu_bitbuffer,
        words_per_batch,
        n,
        alpha,
        sigma,
        mass_threshold,
    )


    cached = _MAIN_CACHE.get(key)

    if cached is not None:
        return cached
    
    # print(f"_get_main_sampler_and_bitbuffer key: {key}")

    bit_buffer = UnpackedBitBuffer(
        generator,
        words_per_batch=words_per_batch,
        use_gpu=use_gpu_bitbuffer,
    )

    sampler = SnappedSampler(
        n=n,
        alpha=alpha,
        sigma=sigma,
        mass_threshold=mass_threshold,
    )

    cached = (sampler, bit_buffer)
    _MAIN_CACHE[key] = cached

    return cached

def _compute_sequential(
    *,
    generator,
    use_gpu_bitbuffer: bool,
    fx_values: np.ndarray,
    snapped_noise_params,
    start_index: int,
    sigma: float,
) -> np.ndarray:
    global _TOTAL_BITS_USED
    distribution_scale = snapped_noise_params.alpha / sigma

    build_and_save_symmetric_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=snapped_noise_params.mass_threshold,
    )

    build_and_save_tail_cache(
        cache_dir=SNAPPED_CACHE_DIR,
        distribution_scale=distribution_scale,
        mass_threshold=snapped_noise_params.mass_threshold,
        max_tail_layers=1,
    )

    sampler, bit_buffer = _get_main_sampler_and_bitbuffer(
        generator=generator,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        n=fx_values.shape[0],
        alpha=snapped_noise_params.alpha,
        sigma=sigma,
        mass_threshold=snapped_noise_params.mass_threshold,
        words_per_batch=snapped_noise_params.words_per_batch,
    )

    bits_before = bit_buffer.get_bits_used()

    _TOTAL_BITS_USED += bit_buffer.get_bits_used() - bits_before

    return sampler.sample_prebuiltCache(
        fx_values=fx_values,
        gamma_a=snapped_noise_params.gamma_a,
        gamma_b=snapped_noise_params.gamma_b,
        start_index=start_index,
        bitbuffer=bit_buffer,
    )

def parallel_compute_snapped_points(
    *,
    generator,
    use_gpu_bitbuffer: bool,
    fx_values: np.ndarray,
    snapped_noise_params,
    start_index: int,
    sigma: float,
) -> np.ndarray:
    global _TOTAL_SAMPLED_VALUES

    worker_count = snapped_noise_params.cpu_parallel_workers
    total_numel = fx_values.shape[0]

    _TOTAL_SAMPLED_VALUES += total_numel

    worker_count = snapped_noise_params.cpu_parallel_workers
    total_numel = fx_values.shape[0]

    use_parallel = (
        worker_count > 1
        and total_numel >= worker_count * 4096
    )

    # print(
    #     "workers =", worker_count,
    #     "total_numel =", total_numel,
    #     "use_parallel =", use_parallel,
    #     "alpha =", snapped_noise_params.alpha,
    # )

    if use_parallel:
        return _compute_parallel(
            fx_values=fx_values,
            snapped_noise_params=snapped_noise_params,
            start_index=start_index,
            sigma=sigma,
        )

    return _compute_sequential(
        generator=generator,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        fx_values=fx_values,
        snapped_noise_params=snapped_noise_params,
        start_index=start_index,
        sigma=sigma,
    )
