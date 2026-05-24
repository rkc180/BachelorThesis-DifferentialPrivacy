import warnings

# from opacusSnappedParallel import shutdown_cpu_pools
# from pythonTorch.snapToGrid import clear_sampling_caches

from opacusSnappedParallelPrebuiltCache import shutdown_cpu_pools
from pythonNew.snapToGridPreBuiltCache import clear_sampling_caches


from opacusCYTHON import shutdown_cpu_pools as shutdown_cython_cpu_pools
from cyNew.snapToGrid import clear_sampling_caches as clear_cython_sampling

warnings.filterwarnings(
    "ignore",
    message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*",
    category=UserWarning,
)

from opacus import PrivacyEngine
from networkCommon import build_model, evaluate, get_device, load_mnist
from OpacusConnectNew import make_snapped_privacy_engine
import torch
import torch.nn as nn
import time

# from __future__ import annotations

from dataclasses import dataclass
import statistics
import time

import torch
from torch import nn
from opacus import PrivacyEngine

from OpacusConnectNew import make_snapped_privacy_engine
from networkCommon import build_model, evaluate, get_device, load_mnist


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0

def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0

@dataclass(frozen=True)
class BenchmarkConfig:
    batch_size: int = 64
    train_subset_size: int = 1024
    test_subset_size: int = 512
    epochs: int = 3

    learning_rate: float = 0.15
    noise_multiplier: float = 1.0
    max_grad_norm: float = 4.0
    delta: float = 1e-5

    snapped_alpha: float = 1.0
    snapped_gamma_a: float = 0.0
    snapped_gamma_b: float = 0.0
    snapped_mass_threshold: float = 0.99


@dataclass(frozen=True)
class BenchmarkCase:
    label: str
    use_snapped: bool
    device: torch.device
    secure_mode: bool = True
    snapped_parallel_workers: int = 1
    snapped_words_per_batch: int = 1 << 20


@dataclass(frozen=True)
class BenchmarkResult:
    label: str

    # run info
    device: str
    total_s: float

    # epoch timing
    epochs: int
    avg_epoch_s: float
    std_epoch_s: float

    # step timing
    steps: int
    avg_step_ms: float
    std_step_ms: float

    # inside optimizer.step()
    avg_clip_ms: float
    avg_add_noise_ms: float
    avg_scale_ms: float
    avg_inner_optimizer_ms: float

    # privacy
    epsilon: float

    # quality
    avg_loss: float
    test_accuracy: float


class OptimizerStepProfiler:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.clip_times = []
        self.add_noise_times = []
        self.scale_times = []
        self.inner_optimizer_times = []
        self._install()

    def _wrap_method(self, method_name, timing_list):
        original_method = getattr(self.optimizer, method_name)

        def wrapped_method(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_method(*args, **kwargs)
            finally:
                timing_list.append(time.perf_counter() - start)

        setattr(self.optimizer, method_name, wrapped_method)

    def _wrap_inner_optimizer_step(self):
        original_step = self.optimizer.original_optimizer.step

        def wrapped_step(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_step(*args, **kwargs)
            finally:
                self.inner_optimizer_times.append(time.perf_counter() - start)

        self.optimizer.original_optimizer.step = wrapped_step

    def _install(self):
        self._wrap_method("clip_and_accumulate", self.clip_times)
        self._wrap_method("add_noise", self.add_noise_times)
        self._wrap_method("scale_grad", self.scale_times)
        self._wrap_inner_optimizer_step()



def make_privacy_engine(case: BenchmarkCase, config: BenchmarkConfig):
    if case.use_snapped:
        return make_snapped_privacy_engine(
            alpha=config.snapped_alpha,
            gamma_a=config.snapped_gamma_a,
            gamma_b=config.snapped_gamma_b,
            mass_threshold=config.snapped_mass_threshold,
            use_gpu_bitbuffer=case.device.type == "cuda",
            words_per_batch=case.snapped_words_per_batch,
            cpu_parallel_workers=case.snapped_parallel_workers,
            secure_mode=True,
        )

    return PrivacyEngine(secure_mode=case.secure_mode)


def run_case(case: BenchmarkCase, config: BenchmarkConfig) -> BenchmarkResult:
    train_loader, test_loader = load_mnist(
        train_batch_size=config.batch_size,
        eval_batch_size=config.batch_size,
        train_subset_size=config.train_subset_size,
        test_subset_size=config.test_subset_size,
    )

    model = build_model().to(case.device)

    base_optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
    )

    criterion = nn.CrossEntropyLoss()

    privacy_engine = make_privacy_engine(case, config)

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=base_optimizer,
        data_loader=train_loader,
        noise_multiplier=config.noise_multiplier,
        max_grad_norm=config.max_grad_norm,
        poisson_sampling=True,
        grad_sample_mode="functorch",
    )

    step_profiler = OptimizerStepProfiler(optimizer) # Check times inside each step of the optimizer

    epoch_times = []
    step_times = []
    losses = []

    model.train()

    total_start = time.perf_counter()

    for _ in range(config.epochs):
        epoch_start = time.perf_counter()

        for images, labels in train_loader:
            images = images.to(case.device)
            labels = labels.to(case.device)

            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()

            step_start = time.perf_counter()
            optimizer.step()
            step_times.append(time.perf_counter() - step_start)

            losses.append(loss.item())

        epoch_times.append(time.perf_counter() - epoch_start)

    total_s = time.perf_counter() - total_start
    test_accuracy = evaluate(model, test_loader, case.device)

    print(f"\nDebug step times for {case.label}")
    print([t * 1000 for t in step_times[:10]])
    print("std all", std(step_times) * 1000)
    print("std after first", std(step_times[1:]) * 1000)

    return BenchmarkResult(
        label=case.label,

        device=case.device.type,
        total_s=total_s,

        epochs=len(epoch_times),
        avg_epoch_s=mean(epoch_times),
        std_epoch_s=std(epoch_times),

        steps=len(step_times),
        avg_step_ms=mean(step_times) * 1000,
        std_step_ms=std(step_times) * 1000,

        avg_clip_ms=mean(step_profiler.clip_times) * 1000,
        avg_add_noise_ms=mean(step_profiler.add_noise_times) * 1000,
        avg_scale_ms=mean(step_profiler.scale_times) * 1000,
        avg_inner_optimizer_ms=mean(step_profiler.inner_optimizer_times) * 1000,

        epsilon=privacy_engine.get_epsilon(delta=config.delta),

        avg_loss=mean(losses),
        test_accuracy=test_accuracy,
)


def build_model_configurations(
    *,
    device: torch.device,
    worker_options: list[int],
    words_per_batch_options: list[int],
) -> list[BenchmarkCase]:
    cases = [
        BenchmarkCase( # Hardcode non-snapped cases using normal PRNG and CSPRNG for comparison
            label="Gaussian using PRNG",
            use_snapped=False,
            device=device,
            secure_mode=False,
        ),
        BenchmarkCase(
            label="Gaussian using CSPRNG",
            use_snapped=False,
            device=device,
            secure_mode=True,
        )
    ]

    for workers in worker_options:
        for words_per_batch in words_per_batch_options:
            cases.append(
                BenchmarkCase(
                    label=f"Snapped using CSPRNG, sampling workers={workers}, buffer words={words_per_batch}",
                    use_snapped=True,
                    device=device,
                    snapped_parallel_workers=workers,
                    snapped_words_per_batch=words_per_batch,
                )
            )

    return cases

LABEL_W = 70

RUN_INFO_W = 8 + 1 + 10
EPOCH_W = 8 + 1 + 14 + 1 + 14
STEP_W = 8 + 1 + 14 + 1 + 14
INNER_STEP_W = 10 + 1 + 10 + 1 + 10 + 1 + 13
PRIVACY_W = 9
QUALITY_W = 10 + 1 + 10


def print_header() -> None:
    group_row = " | ".join(
        [
            f"{'label':<{LABEL_W}}",
            f"{'run info':^{RUN_INFO_W}}",
            f"{'epoch timing':^{EPOCH_W}}",
            f"{'step timing':^{STEP_W}}",
            f"{'inside optimizer.step()':^{INNER_STEP_W}}",
            f"{'privacy':^{PRIVACY_W}}",
            f"{'quality':^{QUALITY_W}}",
        ]
    )

    column_row = " | ".join(
        [
            f"{'run':<{LABEL_W}}",
            f"{'device':^8} {'total_s':^10}",
            f"{'epochs':^8} {'avg_epoch_s':^14} {'std_epoch_s':^14}",
            f"{'steps':^8} {'avg_step_ms':^14} {'std_step_ms':^14}",
            f"{'clip_ms':^10} {'noise_ms':^10} {'scale_ms':^10} {'inner_opt_ms':^13}",
            f"{'epsilon':^9}",
            f"{'loss':^10} {'acc':^10}",
        ]
    )

    print(group_row)
    print(column_row)
    print("-" * len(column_row))


def print_result(result: BenchmarkResult) -> None:
    row = " | ".join(
        [
            f"{result.label:<{LABEL_W}}",
            f"{result.device:^8} {result.total_s:^10.3f}",
            f"{result.epochs:^8} {result.avg_epoch_s:^14.3f} {result.std_epoch_s:^14.3f}",
            f"{result.steps:^8} {result.avg_step_ms:^14.3f} {result.std_step_ms:^14.3f}",
            f"{result.avg_clip_ms:^10.3f} "
            f"{result.avg_add_noise_ms:^10.3f} "
            f"{result.avg_scale_ms:^10.3f} "
            f"{result.avg_inner_optimizer_ms:^13.3f}",
            f"{result.epsilon:^9.4f}",
            f"{result.avg_loss:^10.4f} {result.test_accuracy:^10.4f}",
        ]
    )

    print(row)


def print_best_snapped(results: list[BenchmarkResult], device_name: str) -> None:
    snapped_results = [
        result for result in results
        if result.label.startswith("Snapped")
    ]

    if not snapped_results:
        return

    best = min(snapped_results, key=lambda result: result.avg_step_ms)

    print()
    print(f"Best snapped run on {device_name}")
    print("-" * 80)
    print(f"Run:              {best.label}")
    # print(f"Device:           {best.device}")
    # print(f"Total time:       {best.total_s:.3f} s")
    # print(f"Epochs:           {best.epochs}")
    # print(f"Avg epoch time:   {best.avg_epoch_s:.3f} s")
    # print(f"Std epoch time:   {best.std_epoch_s:.3f} s")
    # print(f"Steps:            {best.steps}")
    # print(f"Avg step time:    {best.avg_step_ms:.3f} ms")
    # print(f"Std step time:    {best.std_step_ms:.3f} ms")
    # print()
    # print("Inside optimizer.step():")
    # print(f"  Clip:           {best.avg_clip_ms:.3f} ms")
    # print(f"  Add noise:      {best.avg_add_noise_ms:.3f} ms")
    # print(f"  Scale grad:     {best.avg_scale_ms:.3f} ms")
    # print(f"  Inner optimizer:{best.avg_inner_optimizer_ms:.3f} ms")
    # print()
    # print(f"Privacy epsilon:  {best.epsilon:.4f}")
    # print(f"Average loss:     {best.avg_loss:.4f}")
    # print(f"Test accuracy:    {best.test_accuracy:.4f}")


def run_device(
    *,
    device: torch.device,
    config: BenchmarkConfig,
    worker_options: list[int],
    words_per_batch_options: list[int],
) -> list[BenchmarkResult]:
    print()
    print(f"{device.type.upper()} BENCHMARK")
    print_header()

    results: list[BenchmarkResult] = []

    cases = build_model_configurations(
        device=device,
        worker_options=worker_options,
        words_per_batch_options=words_per_batch_options,
    )

    for case in cases:
        print(f"\nRunning case: {case.label}")
        
        # # Reset python caches
        # clear_sampling_caches()
        # shutdown_cpu_pools()

        # Reset cython caches
        clear_cython_sampling()
        shutdown_cython_cpu_pools()

        result = run_case(case, config)
        results.append(result)
        print_result(result)

    print_best_snapped(results, device.type.upper())

    return results


def main() -> None:
    config = BenchmarkConfig(
        batch_size=64,
        train_subset_size=1024,
        test_subset_size=512,
        epochs=10,
        noise_multiplier=1.0,  
        max_grad_norm=4.0,
        snapped_alpha=2.0,
        snapped_gamma_a=0.83,
        snapped_gamma_b=0.03,
        snapped_mass_threshold=0.999,
    )

    worker_options = [1, 8, 12] # 1, 2, 3, 4, 5, 6, 7, 8,
    words_per_batch_options = [1 << 17] # 1 << 14, 1 << 15, 1 << 16, 1 << 18

    print(
        f"Benchmark: batch_size={config.batch_size}, "
        f"train_subset_size={config.train_subset_size}, "
        f"test_subset_size={config.test_subset_size}, "
        f"epochs={config.epochs}, "
        f"noise_multiplier={config.noise_multiplier}, "
        f"max_grad_norm={config.max_grad_norm}"
    )

    cpu_device = get_device(use_cpu=True)

    run_device(
        device=cpu_device,
        config=config,
        worker_options=worker_options,
        words_per_batch_options=words_per_batch_options,
    )

    if torch.cuda.is_available():
        cuda_device = get_device(use_cpu=False)

        run_device(
            device=cuda_device,
            config=config,
            worker_options=worker_options,
            words_per_batch_options=words_per_batch_options,
        )


if __name__ == "__main__":
    main()