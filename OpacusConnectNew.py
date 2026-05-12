from dataclasses import dataclass
from opacusSnappedParallel import parallel_compute_snapped_points
from pythonTorch.snapToGrid import SnappedSampler
import numpy as np
import torch
import torchcsprng as csprng
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer, get_optimizer_class
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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

        # # Sampler is recreated only when sampler settings change.
        # self.sampler = None
        # self.sampler_key = None

        # Bit buffer is handled inside the parallel_compute_snapped_points function
    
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
        snapped_np = parallel_compute_snapped_points(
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
    print("This is a module containing the SnappedPrivacyEngine and SnappedDPOptimizer classes. It is not meant to be run directly.")
    # model = nn.Linear(10, 2)

    # dataset = TensorDataset(
    #     torch.randn(128, 10),
    #     torch.randint(0, 2, (128,))
    # )

    # data_loader = DataLoader(dataset, batch_size=32)

    # base_optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # privacy_engine = SnappedPrivacyEngine(secure_mode=True)

    # model, optimizer, private_data_loader = privacy_engine.make_private(
    #     module=model,
    #     optimizer=base_optimizer,
    #     data_loader=data_loader,
    #     noise_multiplier=1.0,
    #     max_grad_norm=1.0,
    # )
    # print("Optimizer type:", type(optimizer))
    # print("Is snapped optimizer:", isinstance(optimizer, SnappedDPOptimizer))

    # criterion = nn.CrossEntropyLoss()

    # for x, y in private_data_loader:
    #     optimizer.zero_grad()

    #     logits = model(x)
    #     loss = criterion(logits, y)

    #     loss.backward()
    #     optimizer.step()

    #     break





        