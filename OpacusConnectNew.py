from dataclasses import dataclass
# from opacusSnappedParallel import parallel_compute_snapped_points 
from opacusSnappedParallelPrebuiltCache import parallel_compute_snapped_points # Use pickle cache
from opacusCYTHON import parallel_compute_snapped_points as parallel_compute_snapped_points_cython # Use Cython implementation without cache
import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed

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
    Minimal custom Opacus optimizer.
    Override the add_noise function to generate snapped noise mechanism instead of regular Gaussian noise.
    """
    def __init__(self, *, snapped_noise_params: SnappedNoiseParams, **kwargs):
        self.snapped_noise_params = snapped_noise_params
        # The generator and secure mode gets set in the super call to the DPOptimizer constructor.
        super().__init__(**kwargs)

        self.reference_buffer=None
        self.buffer_numel=0
        self.snapped_gamma_index = 0
    
    def add_noise(self):
        processed_params = []
        total_numel = 0

        # Step 1: gather all parameters and count total gradient elements
        for p in self.params:
            _check_processed_flag(p.summed_grad)
            processed_params.append(p)
            total_numel += p.summed_grad.numel()

        if total_numel == 0:
            return

        sigma = self.noise_multiplier * self.max_grad_norm

        # Step 2: reinitialize NumPy input buffer ONLY if number of elements changed
        if self.buffer_numel != total_numel:
            self.reference_buffer = np.empty(total_numel, dtype=np.float64)
            self.buffer_numel = total_numel


        # Step 3: copy all p.summed_grad values into the flat NumPy reference buffer
        offset = 0
        for p in processed_params:
            numel = p.summed_grad.numel()
            self.reference_buffer[offset : offset + numel] = (
                p.summed_grad
                .detach()
                .reshape(-1)
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            offset += numel

        # Step 4: compute snapped noise for the entire buffer in parallel
        snapped_np = parallel_compute_snapped_points_cython(
            generator=self.generator,
            use_gpu_bitbuffer=self.snapped_noise_params.use_gpu_bitbuffer,
            fx_values=self.reference_buffer,
            snapped_noise_params=self.snapped_noise_params,
            start_index=self.snapped_gamma_index,
            sigma=sigma,
        )

        self.snapped_gamma_index += total_numel

        # Convert NumPy output back to torch
        snapped_flat = torch.from_numpy(snapped_np)

        # Step 5: split snapped result back into each parameter's p.grad
        offset = 0
        for p in processed_params:
            numel = p.summed_grad.numel()
            grad = snapped_flat[offset : offset + numel].view_as(p)

            if grad.device != p.summed_grad.device or grad.dtype != p.summed_grad.dtype:
                grad = grad.to(
                    device=p.summed_grad.device,
                    dtype=p.summed_grad.dtype,
                )
            p.grad = grad
            offset += numel

        # Step 7: tell Opacus these summed gradients have been processed
        for p in processed_params:
            _mark_as_processed(p.summed_grad)



class SnappedPrivacyEngine(PrivacyEngine):
    def __init__(self, snapped_noise_params: SnappedNoiseParams, accountant="prv", secure_mode=True, **kwargs):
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
        elif noise_generator is not None: # If you want to use another generator whether PRNG or CSPRNG. Note that using PRNG here defeats the purpose of the snapped mechanism.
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
    return SnappedPrivacyEngine(snapped_noise_params=snapped_noise_params, accountant=accountant, secure_mode=secure_mode)



if __name__ == "__main__":
    print("hi, run compareMethods.py to see benchmarks of the snapped mechanism in action!")
    # import numpy as np
    # from cyNew.buildDiscreteGaussian import build_discrete_gaussian_symmetrical as cy_build
    # from pythonNew.buildDiscreteGaussian import build_discrete_gaussian_symmetrical as py_build
    # from pythonNew.buildDiscreteGaussian import DIRECTION_BOTH, DIRECTION_POS, DIRECTION_NEG

    # for direction in [DIRECTION_BOTH, DIRECTION_POS, DIRECTION_NEG]:
    #     for r in [-1.0, -0.5, 0.0, 0.5, 1.0]:
    #         py_o, py_p, py_k = py_build(r=r, start_k=1, direction=direction, distribution_scale=0.5, mass_threshold=0.99)
    #         cy_o, cy_p, cy_k = cy_build(r=r, start_k=1, direction=direction, distribution_scale=0.5, mass_threshold=0.99)

    #         print(direction, r, py_k == cy_k, np.array_equal(np.asarray(py_o), np.asarray(cy_o)), np.max(np.abs(np.asarray(py_p) - np.asarray(cy_p))))






        
