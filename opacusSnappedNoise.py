from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional

import torch
import torchcsprng as csprng

from cy.BitStream import BitBuffer
from cy.snapToGrid import fill_snapped_points_affine_gamma


_BIT_BUFFER_CACHE: dict[tuple[int, bool, int], BitBuffer] = {}
_CPU_POOL_CACHE: dict[int, ProcessPoolExecutor] = {}
_WORKER_BIT_BUFFER_CACHE: dict[tuple[int, int], BitBuffer] = {}


@dataclass(slots=True)
class SnappedNoiseParams:
    alpha: float
    gamma_a: float = 0.0
    gamma_b: float = 0.0
    use_gpu_bitbuffer: bool = False
    words_per_batch: int = 1 << 16
    cpu_parallel_workers: int = 1

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.cpu_parallel_workers < 1:
            raise ValueError("cpu_parallel_workers must be at least 1")


def _get_bit_buffer(
    generator: Optional[torch.Generator],
    params: SnappedNoiseParams,
) -> BitBuffer:
    cache_key = (
        id(generator) if generator is not None else 0,
        params.use_gpu_bitbuffer,
        params.words_per_batch,
    )
    bit_buffer = _BIT_BUFFER_CACHE.get(cache_key)
    if bit_buffer is None:
        bit_buffer = BitBuffer(
            generator,
            use_gpu=params.use_gpu_bitbuffer,
            words_per_batch=params.words_per_batch,
        )
        _BIT_BUFFER_CACHE[cache_key] = bit_buffer
    return bit_buffer


def _get_cpu_pool(max_workers: int) -> ProcessPoolExecutor:
    pool = _CPU_POOL_CACHE.get(max_workers)
    if pool is None:
        pool = ProcessPoolExecutor(max_workers=max_workers)
        _CPU_POOL_CACHE[max_workers] = pool
    return pool


def _get_worker_bit_buffer(chunk_id: int, words_per_batch: int) -> BitBuffer:
    cache_key = (chunk_id, words_per_batch)
    bit_buffer = _WORKER_BIT_BUFFER_CACHE.get(cache_key)
    if bit_buffer is None:
        generator = csprng.create_random_device_generator("/dev/urandom")
        bit_buffer = BitBuffer(
            generator,
            use_gpu=False,
            words_per_batch=words_per_batch,
        )
        _WORKER_BIT_BUFFER_CACHE[cache_key] = bit_buffer
    return bit_buffer

def _sample_snapped_chunk(
    *,
    fx_values,
    alpha: float,
    sigma: float,
    gamma_a: float,
    gamma_b: float,
    start_index: int,
    words_per_batch: int,
    chunk_id: int,
):
    bit_buffer = _get_worker_bit_buffer(chunk_id=chunk_id, words_per_batch=words_per_batch)
    snapped_out = torch.empty(len(fx_values), dtype=torch.float64).numpy()

    fill_snapped_points_affine_gamma(
        fx_values,
        snapped_out,
        alpha=alpha,
        sigma=sigma,
        bitbuf=bit_buffer,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        start_index=start_index,
        symmetric=True,
    )

    return chunk_id, snapped_out


def _generate_parallel(
    *,
    flat_reference_np,
    flat_snapped_np,
    params: SnappedNoiseParams,
    std: float,
    start_index: int,
) -> None:
    worker_count = params.cpu_parallel_workers
    total_numel = flat_reference_np.shape[0]
    chunk_size = (total_numel + worker_count - 1) // worker_count
    pool = _get_cpu_pool(worker_count)

    futures = []
    for chunk_id in range(worker_count):
        chunk_start = chunk_id * chunk_size
        if chunk_start >= total_numel:
            break

        chunk_end = min(chunk_start + chunk_size, total_numel)
        futures.append(
            pool.submit(
                _sample_snapped_chunk,
                fx_values=flat_reference_np[chunk_start:chunk_end],
                alpha=params.alpha,
                sigma=std,
                gamma_a=params.gamma_a,
                gamma_b=params.gamma_b,
                start_index=start_index + chunk_start,
                words_per_batch=params.words_per_batch,
                chunk_id=chunk_id,
            )
        )

    for future in futures:
        chunk_id, snapped_chunk = future.result()
        chunk_start = chunk_id * chunk_size
        flat_snapped_np[chunk_start:chunk_start + snapped_chunk.shape[0]] = snapped_chunk

def generate_snapped_noise(
    *,
    std: float,
    reference: torch.Tensor,
    params: SnappedNoiseParams,
    rng_source: Optional[torch.Generator] = None,
    start_index: int = 0,
    out_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    if std == 0:
        return torch.zeros_like(reference)

    bit_buffer = _get_bit_buffer(generator=rng_source, params=params)

    flat_reference = reference.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    flat_reference_np = flat_reference.numpy()

    flat_snapped = out_buffer if out_buffer is not None else torch.empty_like(flat_reference)
    flat_snapped_np = flat_snapped.numpy()

    use_parallel = (
        params.cpu_parallel_workers > 1
        and flat_reference_np.shape[0] >= params.cpu_parallel_workers * 4096
    )

    if use_parallel:
        _generate_parallel(
            flat_reference_np=flat_reference_np,
            flat_snapped_np=flat_snapped_np,
            params=params,
            std=std,
            start_index=start_index,
        )
    else:
        fill_snapped_points_affine_gamma(
            flat_reference_np,
            flat_snapped_np,
            alpha=params.alpha,
            sigma=std,
            bitbuf=bit_buffer,
            gamma_a=params.gamma_a,
            gamma_b=params.gamma_b,
            start_index=start_index,
            symmetric=True,
        )

    return flat_snapped.view(reference.shape).to(
        device=reference.device,
        dtype=reference.dtype,
    )