# from opacusSnappedNoise import SnappedNoiseParams
# from pythonTorch.snapToGrid import SnappedSampler
# from pythonTorch.BitBuffer import UnpackedBitBuffer
# import numpy as np



# def parallel_compute_snapped_points(sampler, generator, use_gpu_bitbuffer, fx_values, snapped_noise_params, start_index):
#     # In a real implementation, this would involve splitting the work across multiple threads or processes.
#     # For now, we'll just call the existing method to compute the noise sequentially.

#     bit_buffer = UnpackedBitBuffer(generator, words_per_batch=snapped_noise_params.words_per_batch, use_gpu=use_gpu_bitbuffer) # Need to parallel so not to create all the time.

#     # return sampler.sample(fx_values=fx_values, gamma_a=snapped_noise_params.gamma_a, gamma_b=snapped_noise_params.gamma_b, start_index=start_index, bitbuffer=bit_buffer)
#     return sampler.sample_batch_byR(fx_values=fx_values, gamma_a=snapped_noise_params.gamma_a, gamma_b=snapped_noise_params.gamma_b, start_index=start_index, bitbuffer=bit_buffer)


from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import torch
import torchcsprng as csprng

from pythonTorch.snapToGrid import SnappedSampler
from pythonTorch.BitBuffer import UnpackedBitBuffer
from opacusSnappedNoise import SnappedNoiseParams


_CPU_POOL_CACHE: dict[int, ProcessPoolExecutor] = {}

# This stores the sampler and bit buffer used in the sequential/main-process path.
_MAIN_CACHE: dict[
    tuple[int, bool, int, int, float, float, float],
    tuple[SnappedSampler, UnpackedBitBuffer],
] = {}

_WORKER_CACHE: dict[
    tuple[int, int, bool, int, float, float, float],
    tuple[SnappedSampler, UnpackedBitBuffer],
] = {}


def _get_cpu_pool(worker_count: int) -> ProcessPoolExecutor:
    pool = _CPU_POOL_CACHE.get(worker_count)

    if pool is None:
        pool = ProcessPoolExecutor(max_workers=worker_count)
        _CPU_POOL_CACHE[worker_count] = pool

    return pool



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
    key = (worker_id, words_per_batch, use_gpu_bitbuffer, n, alpha, sigma, mass_threshold)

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


def _compute_sequential(
    *,
    generator,
    use_gpu_bitbuffer: bool,
    fx_values: np.ndarray,
    snapped_noise_params,
    start_index: int,
    sigma: float,
) -> np.ndarray:
    sampler, bit_buffer = _get_main_sampler_and_bitbuffer(
        generator=generator,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        n=fx_values.shape[0],
        alpha=snapped_noise_params.alpha,
        sigma=sigma,
        mass_threshold=snapped_noise_params.mass_threshold,
        words_per_batch=snapped_noise_params.words_per_batch,
    )

    return sampler.sample_batch_byR(
        fx_values=fx_values,
        gamma_a=snapped_noise_params.gamma_a,
        gamma_b=snapped_noise_params.gamma_b,
        start_index=start_index,
        bitbuffer=bit_buffer,
    )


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

    snapped_chunk = sampler.sample_batch_byR(
        fx_values=fx_chunk,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        start_index=start_index,
        bitbuffer=bit_buffer,
    )

    return chunk_start, snapped_chunk.copy()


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

    pool = _get_cpu_pool(worker_count)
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

    for future in futures:
        chunk_start, snapped_chunk = future.result()
        chunk_end = chunk_start + snapped_chunk.shape[0]
        snapped_out[chunk_start:chunk_end] = snapped_chunk

    return snapped_out


def parallel_compute_snapped_points(
    *,
    generator,
    use_gpu_bitbuffer: bool,
    fx_values: np.ndarray,
    snapped_noise_params: SnappedNoiseParams,
    start_index: int,
    sigma: float,
) -> np.ndarray:
    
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