from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from typing import Optional

import torch
import torchcsprng as csprng
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer, get_optimizer_class
from sampling.BitStream_cy import BitBuffer
from sampling.snapToGrid_cy import fill_snapped_points_affine_gamma

_BIT_BUFFER_CACHE: dict[tuple[int, bool, int], object] = {}
_SNAPPED_OPTIMIZER_CLASS_CACHE: dict[type, type] = {}
_CPU_POOL_CACHE: dict[int, ProcessPoolExecutor] = {}


@dataclass(slots=True)
class SnappedNoiseConfig:
    alpha: float
    gamma_mode: str = "constant"
    gamma: float = 0.0
    gamma_a: float = 0.0
    gamma_b: float = 0.0
    use_gpu_bitbuffer: bool = False
    words_per_batch: int = 1 << 16
    cpu_parallel_workers: int = 1
    deterministic_seed: int | None = None
    secure_mode: bool = False

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.gamma_mode not in ("constant", "affine"):
            raise ValueError("gamma_mode must be 'constant' or 'affine'")
        if self.cpu_parallel_workers < 1:
            raise ValueError("cpu_parallel_workers must be at least 1")


def _buffer_cache_key(
    generator: Optional[torch.Generator],
    use_gpu_bitbuffer: bool,
    words_per_batch: int,
) -> tuple[int, bool, int]:
    return (id(generator) if generator is not None else 0, use_gpu_bitbuffer, words_per_batch)


def _get_bit_buffer(
    generator: Optional[torch.Generator],
    config: SnappedNoiseConfig,
):
    cache_key = _buffer_cache_key(
        generator=generator,
        use_gpu_bitbuffer=config.use_gpu_bitbuffer,
        words_per_batch=config.words_per_batch,
    )
    bit_buffer = _BIT_BUFFER_CACHE.get(cache_key)
    if bit_buffer is not None:
        return bit_buffer

    bit_buffer = BitBuffer(
        generator,
        use_gpu=config.use_gpu_bitbuffer,
        words_per_batch=config.words_per_batch,
    )

    _BIT_BUFFER_CACHE[cache_key] = bit_buffer
    return bit_buffer


def clear_bit_buffer_cache() -> None:
    _BIT_BUFFER_CACHE.clear()


def _get_cpu_pool(max_workers: int) -> ProcessPoolExecutor:
    pool = _CPU_POOL_CACHE.get(max_workers)
    if pool is not None:
        return pool

    pool = ProcessPoolExecutor(max_workers=max_workers)
    _CPU_POOL_CACHE[max_workers] = pool
    return pool


def _default_parallel_workers() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


_WORKER_BIT_BUFFER_CACHE: dict[tuple[bool, int | None, int, int], BitBuffer] = {}


def _get_worker_bit_buffer(
    *,
    secure_mode: bool,
    deterministic_seed: int | None,
    worker_id: int,
    words_per_batch: int,
) -> BitBuffer:
    cache_key = (secure_mode, deterministic_seed, worker_id, words_per_batch)
    cached = _WORKER_BIT_BUFFER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if secure_mode:
        if deterministic_seed is None:
            generator = csprng.create_random_device_generator("/dev/urandom")
        else:
            generator = csprng.create_mt19937_generator(deterministic_seed + worker_id)
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed((deterministic_seed or torch.seed()) + worker_id)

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
    gamma_mode: str,
    gamma: float,
    gamma_a: float,
    gamma_b: float,
    start_index: int,
    words_per_batch: int,
    secure_mode: bool,
    deterministic_seed: int | None,
    worker_id: int,
):
    bit_buffer = _get_worker_bit_buffer(
        secure_mode=secure_mode,
        deterministic_seed=deterministic_seed,
        worker_id=worker_id,
        words_per_batch=words_per_batch,
    )
    snapped_out = torch.empty(len(fx_values), dtype=torch.float64).numpy()

    if gamma_mode == "constant":
        fill_snapped_points_affine_gamma(
            fx_values,
            snapped_out,
            alpha=alpha,
            sigma=sigma,
            bitbuf=bit_buffer,
            gamma_a=0.0,
            gamma_b=gamma,
            start_index=start_index,
            symmetric=True,
        )
    else:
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

    return worker_id, snapped_out


def _make_seeded_secure_generator(seed: int) -> torch.Generator:
    return csprng.create_mt19937_generator(seed)


def apply_deterministic_secure_seed(
    privacy_engine: PrivacyEngine,
    *,
    deterministic_secure_seed: int | None = None,
) -> PrivacyEngine:
    if deterministic_secure_seed is None or not privacy_engine.secure_mode:
        return privacy_engine

    privacy_engine.secure_rng = _make_seeded_secure_generator(deterministic_secure_seed)
    return privacy_engine


def make_default_privacy_engine(
    *,
    accountant: str = "prv",
    secure_mode: bool = False,
    deterministic_secure_seed: int | None = None,
) -> PrivacyEngine:
    privacy_engine = PrivacyEngine(
        accountant=accountant,
        secure_mode=secure_mode,
    )
    return apply_deterministic_secure_seed(
        privacy_engine,
        deterministic_secure_seed=deterministic_secure_seed,
    )


def generate_snapped_noise(
    *,
    std: float,
    reference: torch.Tensor,
    config: SnappedNoiseConfig,
    rng_source: Optional[torch.Generator] = None,
    start_index: int = 0,
    out_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    zeros = torch.zeros_like(reference)
    if std == 0:
        return zeros

    bit_buffer = _get_bit_buffer(generator=rng_source, config=config)

    flat_reference = reference.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    flat_reference_np = flat_reference.numpy()
    flat_snapped = out_buffer
    if flat_snapped is None:
        flat_snapped = torch.empty_like(flat_reference)
    flat_snapped_np = flat_snapped.numpy()

    if config.cpu_parallel_workers > 1 and flat_reference_np.shape[0] >= config.cpu_parallel_workers * 4096:
        worker_count = config.cpu_parallel_workers
        chunk_size = (flat_reference_np.shape[0] + worker_count - 1) // worker_count
        pool = _get_cpu_pool(worker_count)
        futures = []

        for worker_id in range(worker_count):
            chunk_start = worker_id * chunk_size
            if chunk_start >= flat_reference_np.shape[0]:
                break
            chunk_end = min(chunk_start + chunk_size, flat_reference_np.shape[0])
            futures.append(
                pool.submit(
                    _sample_snapped_chunk,
                    fx_values=flat_reference_np[chunk_start:chunk_end],
                    alpha=config.alpha,
                    sigma=std,
                    gamma_mode=config.gamma_mode,
                    gamma=config.gamma,
                    gamma_a=config.gamma_a,
                    gamma_b=config.gamma_b,
                    start_index=start_index + chunk_start,
                    words_per_batch=config.words_per_batch,
                    secure_mode=config.secure_mode,
                    deterministic_seed=config.deterministic_seed,
                    worker_id=worker_id,
                )
            )

        for future in futures:
            worker_id, snapped_chunk = future.result()
            chunk_start = worker_id * chunk_size
            chunk_end = chunk_start + snapped_chunk.shape[0]
            flat_snapped_np[chunk_start:chunk_end] = snapped_chunk
    else:
        if config.gamma_mode == "constant":
            fill_snapped_points_affine_gamma(
                flat_reference_np,
                flat_snapped_np,
                alpha=config.alpha,
                sigma=std,
                bitbuf=bit_buffer,
                gamma_a=0.0,
                gamma_b=config.gamma,
                start_index=start_index,
                symmetric=True,
            )
        else:
            fill_snapped_points_affine_gamma(
                flat_reference_np,
                flat_snapped_np,
                alpha=config.alpha,
                sigma=std,
                bitbuf=bit_buffer,
                gamma_a=config.gamma_a,
                gamma_b=config.gamma_b,
                start_index=start_index,
                symmetric=True,
            )

    return flat_snapped.view(reference.shape).to(
        device=reference.device,
        dtype=reference.dtype,
    )


class SnappedNoiseMixin:
    snapped_noise_config: SnappedNoiseConfig

    def __init__(
        self,
        *,
        snapped_noise_config: SnappedNoiseConfig,
        snapped_rng_source: Optional[torch.Generator] = None,
        **kwargs,
    ):
        self.snapped_noise_config = snapped_noise_config
        self.snapped_rng_source = snapped_rng_source
        self.snapped_gamma_index = 0
        self._flat_numel = 0
        self._flat_reference_buffer = None
        self._flat_output_buffer = None
        super().__init__(**kwargs)

    def add_noise(self):
        processed_params = []
        total_numel = 0

        for p in self.params:
            self._check_processed_flag(p.summed_grad)
            processed_params.append(p)
            total_numel += p.summed_grad.numel()

        if total_numel:
            if self._flat_numel != total_numel:
                self._flat_reference_buffer = torch.empty(total_numel, dtype=torch.float64, device="cpu")
                self._flat_output_buffer = torch.empty(total_numel, dtype=torch.float64, device="cpu")
                self._flat_numel = total_numel

            offset = 0
            for p in processed_params:
                numel = p.summed_grad.numel()
                self._flat_reference_buffer[offset:offset + numel].copy_(
                    p.summed_grad.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
                )
                offset += numel

            start_index = self.snapped_gamma_index
            snapped_flat = generate_snapped_noise(
                std=self.noise_multiplier * self.max_grad_norm,
                reference=self._flat_reference_buffer,
                config=self.snapped_noise_config,
                rng_source=self.snapped_rng_source,
                start_index=start_index,
                out_buffer=self._flat_output_buffer,
            )
            self.snapped_gamma_index += total_numel

            offset = 0
            for p in processed_params:
                numel = p.summed_grad.numel()
                p.grad = snapped_flat[offset:offset + numel].view_as(p).to(
                    device=p.summed_grad.device,
                    dtype=p.summed_grad.dtype,
                )
                offset += numel

        for p in processed_params:
            self._mark_as_processed(p.summed_grad)

    @staticmethod
    def _check_processed_flag(obj):
        from opacus.optimizers.optimizer import _check_processed_flag

        return _check_processed_flag(obj)

    @staticmethod
    def _mark_as_processed(obj):
        from opacus.optimizers.optimizer import _mark_as_processed

        return _mark_as_processed(obj)


def _get_snapped_optimizer_class(base_class: type[DPOptimizer]) -> type[DPOptimizer]:
    snapped_class = _SNAPPED_OPTIMIZER_CLASS_CACHE.get(base_class)
    if snapped_class is not None:
        return snapped_class

    snapped_class = type(
        f"Snapped{base_class.__name__}",
        (SnappedNoiseMixin, base_class),
        {},
    )
    _SNAPPED_OPTIMIZER_CLASS_CACHE[base_class] = snapped_class
    return snapped_class


class SnappedPrivacyEngine(PrivacyEngine):
    def __init__(
        self,
        *,
        snapped_noise: SnappedNoiseConfig,
        accountant: str = "prv",
        secure_mode: bool = False,
    ):
        super().__init__(accountant=accountant, secure_mode=secure_mode)
        self.snapped_noise = snapped_noise
        self.standard_rng = torch.Generator(device="cpu")
        self.standard_rng.manual_seed(torch.seed())

    def _prepare_optimizer(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        noise_multiplier: float,
        max_grad_norm,
        expected_batch_size: int,
        loss_reduction: str = "mean",
        distributed: bool = False,
        clipping: str = "flat",
        noise_generator=None,
        grad_sample_mode="hooks",
        **kwargs,
    ) -> DPOptimizer:
        if isinstance(optimizer, DPOptimizer):
            optimizer = optimizer.original_optimizer

        snapped_rng_source = self.secure_rng if self.secure_mode else self.standard_rng

        base_optimizer_class = get_optimizer_class(
            clipping=clipping,
            distributed=distributed,
            grad_sample_mode=grad_sample_mode,
        )
        snapped_optimizer_class = _get_snapped_optimizer_class(base_optimizer_class)

        return snapped_optimizer_class(
            optimizer=optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=None,
            secure_mode=self.secure_mode,
            snapped_noise_config=self.snapped_noise,
            snapped_rng_source=snapped_rng_source,
            **kwargs,
        )


class SnappedDPOptimizer(_get_snapped_optimizer_class(DPOptimizer)):
    pass


def make_snapped_privacy_engine(
    *,
    alpha: float,
    gamma_mode: str = "affine",
    gamma: float = 0.0,
    gamma_a: float | None = None,
    gamma_b: float | None = None,
    use_gpu_bitbuffer: bool | None = None,
    words_per_batch: int = 1 << 16,
    cpu_parallel_workers: int | None = None,
    accountant: str = "prv",
    secure_mode: bool = True,
    deterministic_secure_seed: int | None = None,
) -> SnappedPrivacyEngine:
    if use_gpu_bitbuffer is None:
        use_gpu_bitbuffer = torch.cuda.is_available()

    if gamma_mode == "affine":
        if gamma_a is None:
            gamma_a = torch.rand(1).item()
        if gamma_b is None:
            gamma_b = torch.rand(1).item()
    else:
        gamma_a = 0.0 if gamma_a is None else gamma_a
        gamma_b = 0.0 if gamma_b is None else gamma_b

    config = SnappedNoiseConfig(
        alpha=alpha,
        gamma_mode=gamma_mode,
        gamma=gamma,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        words_per_batch=words_per_batch,
        cpu_parallel_workers=_default_parallel_workers() if cpu_parallel_workers is None else cpu_parallel_workers,
        deterministic_seed=deterministic_secure_seed,
        secure_mode=secure_mode,
    )
    privacy_engine = SnappedPrivacyEngine(
        snapped_noise=config,
        accountant=accountant,
        secure_mode=secure_mode,
    )
    return apply_deterministic_secure_seed(
        privacy_engine,
        deterministic_secure_seed=deterministic_secure_seed,
    )
