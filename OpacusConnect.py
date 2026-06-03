from dataclasses import dataclass
from typing import Literal
import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed
from cythonImp.opacusCYTHON import (
    parallel_compute_snapped_points as parallel_compute_snapped_points_cython,
)
from opacusPYTHON import parallel_compute_snapped_points as parallel_compute_snapped_points_python


@dataclass(slots=True)
class SnappedNoiseParams:
    alpha: float
    gamma_a: float = 0.0
    gamma_b: float = 0.0
    use_gpu_bitbuffer: bool = False
    words_per_batch: int = 1 << 20
    cpu_parallel_workers: int = 1
    mass_threshold: float = 0.99

    def __post_init__(self) -> None:
        if self.alpha < 1:
            raise ValueError("alpha must be atleast 1")
        if self.cpu_parallel_workers < 1:
            raise ValueError("cpu_parallel_workers must be at least 1")


class SnappedDPOptimizer(DPOptimizer):
    """
    SnappedDPOptimizer is an extended Opacus optimizer using the Dithered-Gaussian (snapped) mechanism instead of Gaussian noise.

    Keeps a persistent CPU float64 Torch buffer plus NumPy view, and batches CUDA transfers through flat tensors with a single CUDA device
    """

    def __init__(self, *, snapped_noise_params: SnappedNoiseParams, **kwargs):
        self.snapped_noise_params = snapped_noise_params
        # The generator and secure mode gets set in the super call to the DPOptimizer constructor.
        super().__init__(**kwargs)

        self.reference_cpu_torch_buffer: torch.Tensor | None = None
        self.reference_cpu_numpy_buffer: np.ndarray | None = None
        self.buffer_numel = 0
        self.reference_buffer_is_pinned = False

        self.cuda_pack_buffer: torch.Tensor | None = None
        self.cuda_pack_device: torch.device | None = None

        self.snapped_gamma_index = 0

        self.cuda_snapped_buffer: torch.Tensor | None = None
        self.cuda_snapped_buffer_device: torch.device | None = None
        self.cuda_snapped_buffer_dtype: torch.dtype | None = None

    def _ensure_reference_buffer(self, *, total_numel: int, pin_memory: bool) -> None:
        if (
            self.reference_cpu_torch_buffer is not None
            and self.reference_cpu_numpy_buffer is not None
            and self.buffer_numel == total_numel
            and self.reference_buffer_is_pinned == pin_memory
        ):
            return

        try:
            self.reference_cpu_torch_buffer = torch.empty(
                total_numel,
                dtype=torch.float64,
                device="cpu",
                pin_memory=pin_memory,
            )
            self.reference_buffer_is_pinned = pin_memory
        except RuntimeError:
            # If pinning fails (e.g., due to insufficient memory), fall back to unpinned memory.
            self.reference_cpu_torch_buffer = torch.empty(
                total_numel,
                dtype=torch.float64,
                device="cpu",
            )
            self.reference_buffer_is_pinned = False

        self.reference_cpu_numpy_buffer = self.reference_cpu_torch_buffer.numpy()
        self.buffer_numel = total_numel
        self.cuda_pack_buffer = None
        self.cuda_pack_device = None

    def _ensure_cuda_pack_buffer(self, total_numel: int, device: torch.device) -> torch.Tensor:
        if (
            self.cuda_pack_buffer is None
            or self.cuda_pack_buffer.numel() != total_numel
            or self.cuda_pack_device != device
        ):
            self.cuda_pack_buffer = torch.empty(
                total_numel,
                dtype=torch.float64,
                device=device,
            )
            self.cuda_pack_device = device

        return self.cuda_pack_buffer
    
    def _ensure_cuda_snapped_buffer(
        self,
        *,
        total_numel: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            self.cuda_snapped_buffer is None
            or self.cuda_snapped_buffer.numel() != total_numel
            or self.cuda_snapped_buffer_device != device
            or self.cuda_snapped_buffer_dtype != dtype
        ):
            self.cuda_snapped_buffer = torch.empty(
                total_numel,
                device=device,
                dtype=dtype,
            )
            self.cuda_snapped_buffer_device = device
            self.cuda_snapped_buffer_dtype = dtype

        return self.cuda_snapped_buffer


    def _pack_gradients_in_buffer(self, *, processed_params, total_numel: int, use_cuda_pack: bool, device: torch.device) -> None:
        if use_cuda_pack:
            pack_buffer = self._ensure_cuda_pack_buffer(total_numel, device)
            non_blocking = device.type == "cuda" and self.reference_buffer_is_pinned
            offset = 0

            for p in processed_params:
                flat = p.summed_grad.detach().reshape(-1)
                numel = flat.numel()
                pack_buffer[offset : offset + numel].copy_(flat, non_blocking)
                offset += numel

            self.reference_cpu_torch_buffer.copy_(pack_buffer, non_blocking)
            return
           
        offset = 0
        for p in processed_params:
            flat = p.summed_grad.detach().reshape(-1)
            numel = flat.numel()
            self.reference_cpu_torch_buffer[offset : offset + numel].copy_(
                flat,
                non_blocking=False,
            )
            offset += numel

        
    def _write_snapped_grads(
        self,
        *,
        device,
        dtype,
        processed_params,
        snapped_np: np.ndarray,
    ) -> None:
        snapped_flat_cpu = torch.from_numpy(snapped_np)

        if device.type == "cuda":
            snapped_flat = self._ensure_cuda_snapped_buffer(
                total_numel=snapped_flat_cpu.numel(),
                device=device,
                dtype=dtype,
            )

            snapped_flat.copy_(
                snapped_flat_cpu.to(dtype=dtype),
                non_blocking=self.reference_buffer_is_pinned,
            )
        else:
            snapped_flat = snapped_flat_cpu.to(dtype=dtype)

        offset = 0
        for p in processed_params:
            numel = p.summed_grad.numel()
            p.grad = snapped_flat[offset : offset + numel].view_as(p)
            offset += numel

    # def _write_snapped_grads(self, *, device, dtype, processed_params, snapped_np: np.ndarray) -> None:
    #     snapped_flat_cpu = torch.from_numpy(snapped_np)

    #     snapped_flat = snapped_flat_cpu.to(
    #         device=device,
    #         dtype= dtype,
    #         non_blocking=device.type == "cuda" and self.reference_buffer_is_pinned,
    #     )

    #     offset = 0
    #     for p in processed_params:
    #         numel = p.summed_grad.numel()
    #         p.grad = snapped_flat[offset : offset + numel].view_as(p)
    #         offset += numel

    #     return

    # def scale_grad(self):
    #     before_parts = []

    #     if not hasattr(self, "_printed_final_grad_stats"):
    #         for p in self.params:
    #             if p.grad is not None:
    #                 before_parts.append(
    #                     p.grad.detach().cpu().double().reshape(-1).clone()
    #                 )

    #     super().scale_grad()

    #     if hasattr(self, "_printed_final_grad_stats"):
    #         return

    #     after_parts = []

    #     for p in self.params:
    #         if p.grad is not None:
    #             after_parts.append(
    #                 p.grad.detach().cpu().double().reshape(-1)
    #             )

    #     if not after_parts:
    #         self._printed_final_grad_stats = True
    #         return

    #     final_grad = torch.cat(after_parts).numpy()
    #     abs_final_grad = np.abs(final_grad)

    #     before_grad = torch.cat(before_parts).numpy()
    #     nonzero_mask = np.abs(before_grad) > 1e-12

    #     if np.any(nonzero_mask):
    #         scale_factor = float(
    #             np.median(
    #                 np.abs(final_grad[nonzero_mask] / before_grad[nonzero_mask])
    #             )
    #         )
    #     else:
    #         scale_factor = 0.0

    #     final_grid_spacing = self.snapped_noise_params.alpha * scale_factor

    #     print(
    #         "final averaged grad abs stats:",
    #         f"mean={np.mean(abs_final_grad):.6g}",
    #         f"median={np.median(abs_final_grad):.6g}",
    #         f"p90={np.percentile(abs_final_grad, 90):.6g}",
    #         f"p99={np.percentile(abs_final_grad, 99):.6g}",
    #         f"max={np.max(abs_final_grad):.6g}",
    #         f"final_grid_spacing={final_grid_spacing:.6g}",
    #         f"frac_lt_final_grid={np.mean(abs_final_grad < final_grid_spacing):.4f}",
    #     )

    #     self._printed_final_grad_stats = True

    def add_noise(self):
        processed_params = []
        total_numel = 0

        for p in self.params:
            _check_processed_flag(p.summed_grad)
            processed_params.append(p)
            total_numel += p.summed_grad.numel()

        if total_numel == 0:
            return

        sigma = self.noise_multiplier * self.max_grad_norm

        device, dtype = self.params[0].summed_grad.device, self.params[0].summed_grad.dtype
        on_cuda = (device.type == "cuda")

        self._ensure_reference_buffer(
            total_numel=total_numel,
            pin_memory=on_cuda,
        )
        self._pack_gradients_in_buffer(
            processed_params=processed_params,
            total_numel=total_numel,
            use_cuda_pack=on_cuda,
            device=device,
        )

        ref = self.reference_cpu_numpy_buffer


        # if not hasattr(self, "_printed_grad_stats"):
        #     abs_ref = np.abs(ref)

        #     print(
        #         "summed_grad abs stats:",
        #         f"mean={np.mean(abs_ref):.6g}",
        #         f"median={np.median(abs_ref):.6g}",
        #         f"p90={np.percentile(abs_ref, 90):.6g}",
        #         f"p99={np.percentile(abs_ref, 99):.6g}",
        #         f"max={np.max(abs_ref):.6g}",
        #         f"frac_lt_alpha={np.mean(abs_ref < self.snapped_noise_params.alpha):.4f}",
        #     )

        #     self._printed_grad_stats = True

        # print(
        #     "before:",
        #     np.mean(np.abs(ref)),
        #     np.median(np.abs(ref)),
        # )

        # Change cython to python in the following function for python implementation
        snapped_np = parallel_compute_snapped_points_cython(
            generator=self.generator,
            use_gpu_bitbuffer=self.snapped_noise_params.use_gpu_bitbuffer,
            fx_values=self.reference_cpu_numpy_buffer,
            snapped_noise_params=self.snapped_noise_params,
            start_index=self.snapped_gamma_index,
            sigma=sigma,
        )

        # print(
        #     "after:",
        #     np.mean(np.abs(snapped_np)),
        #     np.median(np.abs(snapped_np)),
        # )
        self.snapped_gamma_index += total_numel

        self._write_snapped_grads(
            processed_params=processed_params,
            snapped_np=snapped_np,
            device=device,
            dtype=dtype,
        )

        for p in processed_params:
            _mark_as_processed(p.summed_grad)


class SnappedPrivacyEngine(PrivacyEngine):
    def __init__(
        self,
        snapped_noise_params: SnappedNoiseParams,
        accountant="prv",
        secure_mode=True,
        **kwargs,
    ):
        self.snapped_noise_params = snapped_noise_params
        super().__init__(accountant=accountant, secure_mode=secure_mode, **kwargs)

    def _prepare_optimizer(
        self,
        *,
        optimizer,
        noise_multiplier,
        max_grad_norm,
        expected_batch_size,
        loss_reduction="mean",
        distributed=False,
        clipping="flat",
        noise_generator=None,
        grad_sample_mode="hooks",
        **kwargs,
    ):
        if isinstance(optimizer, DPOptimizer):
            optimizer = optimizer.original_optimizer

        generator = None
        if self.secure_mode:
            generator = self.secure_rng
        elif noise_generator is not None:
            generator = noise_generator

        return SnappedDPOptimizer(
            snapped_noise_params=self.snapped_noise_params,
            optimizer=optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=generator,
            secure_mode=self.secure_mode,
            **kwargs,
        )


def make_snapped_privacy_engine(
    *,
    alpha: float,
    gamma_a: float = 0.0,
    gamma_b: float = 0.0,
    mass_threshold: float = 0.99,
    use_gpu_bitbuffer: bool = False,
    words_per_batch: int = 1 << 20,
    cpu_parallel_workers: int = 1,
    accountant="prv",
    secure_mode=True,
) -> SnappedPrivacyEngine:
    snapped_noise_params = SnappedNoiseParams(
        alpha=alpha,
        gamma_a=gamma_a,
        gamma_b=gamma_b,
        mass_threshold=mass_threshold,
        use_gpu_bitbuffer=use_gpu_bitbuffer,
        words_per_batch=words_per_batch,
        cpu_parallel_workers=cpu_parallel_workers,
    )
    return SnappedPrivacyEngine(
        snapped_noise_params=snapped_noise_params,
        accountant=accountant,
        secure_mode=secure_mode,
    )
