from typing import Optional

from opacusSnappedNoise import SnappedNoiseParams, generate_snapped_noise
import torch
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import _mark_as_processed, _check_processed_flag


class SnappedDPOptimizer(DPOptimizer):
    def __init__(
        self,
        *,
        snapped_noise_params: SnappedNoiseParams,
        snapped_rng_source: Optional[torch.Generator] = None,
        **kwargs,
    ):
        self.snapped_noise_params = snapped_noise_params
        self.snapped_rng_source = snapped_rng_source
        self.snapped_gamma_index = 0
        self._buffer_numel = 0
        self._reference_buffer = None
        self._output_buffer = None
        super().__init__(**kwargs)

    def add_noise(self):
        processed_params = []
        total_numel = 0

        for p in self.params:
            _check_processed_flag(p.summed_grad)
            processed_params.append(p)
            total_numel += p.summed_grad.numel()

        if total_numel:
            if self._buffer_numel != total_numel:
                self._reference_buffer = torch.empty(total_numel, dtype=torch.float64, device="cpu")
                self._output_buffer = torch.empty(total_numel, dtype=torch.float64, device="cpu")
                self._buffer_numel = total_numel

            offset = 0
            for p in processed_params:
                numel = p.summed_grad.numel()
                self._reference_buffer[offset : offset + numel].copy_(
                    p.summed_grad.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
                )
                offset += numel

            start_index = self.snapped_gamma_index
            snapped_flat = generate_snapped_noise(
                std=self.noise_multiplier * self.max_grad_norm,
                reference=self._reference_buffer,
                params=self.snapped_noise_params,
                rng_source=self.snapped_rng_source,
                start_index=start_index,
                out_buffer=self._output_buffer,
            )
            self.snapped_gamma_index += total_numel

            offset = 0
            for p in processed_params:
                numel = p.summed_grad.numel()
                p.grad = snapped_flat[offset : offset + numel].view_as(p).to(
                    device=p.summed_grad.device,
                    dtype=p.summed_grad.dtype,
                )
                offset += numel

        for p in processed_params:
            _mark_as_processed(p.summed_grad)

class SnappedPrivacyEngine(PrivacyEngine):
    def __init__(
        self,
        *,
        snapped_noise: SnappedNoiseParams,
        accountant: str = "prv",
    ):
        super().__init__(accountant=accountant, secure_mode=True)
        self.snapped_noise = snapped_noise

    def _prepare_optimizer(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        noise_multiplier: float,
        max_grad_norm,
        expected_batch_size: int,
        loss_reduction: str = "mean",
        **kwargs,
    ) -> DPOptimizer:
        if isinstance(optimizer, DPOptimizer):
            optimizer = optimizer.original_optimizer

        return SnappedDPOptimizer(
            optimizer=optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=None,
            snapped_noise_params=self.snapped_noise,
            snapped_rng_source=self.secure_rng,
            **kwargs,
        )

def make_snapped_privacy_engine(
    *,
    alpha: float,
    gamma_a: float | None = None,
    gamma_b: float | None = None,
    use_gpu_bitbuffer: bool | None = None,
    words_per_batch: int = 1 << 16,
    cpu_parallel_workers: int | None = None,
    accountant: str = "prv",
) -> SnappedPrivacyEngine:
    if use_gpu_bitbuffer is None:
        use_gpu_bitbuffer = torch.cuda.is_available()

    if gamma_a is None:
        gamma_a = torch.rand(1).item()
    if gamma_b is None:
        gamma_b = torch.rand(1).item()

    params = SnappedNoiseParams(
        alpha=alpha,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        words_per_batch=words_per_batch,
        cpu_parallel_workers=1 if cpu_parallel_workers is None else cpu_parallel_workers,
    )
    privacy_engine = SnappedPrivacyEngine(
        snapped_noise=params,
        accountant=accountant,
    )
    return privacy_engine
