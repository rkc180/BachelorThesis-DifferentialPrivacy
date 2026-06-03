from datetime import datetime as dt
import gc
import json
import math
from pathlib import Path
import warnings


from opacusPYTHON import shutdown_cpu_pools
from pythonImp.snapToGridPreBuiltCache import clear_sampling_caches

from cythonImp.snapToGrid import clear_sampling_caches as clear_sampling_caches_cython
from cythonImp.opacusCYTHON import clear_parallel_caches as clear_parallel_caches_cython


from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from networkCommon import build_model, evaluate, get_device, load_mnist
from OpacusConnect import make_snapped_privacy_engine
import torch
import torch.nn as nn
import time
from dataclasses import dataclass
from typing import Literal
import statistics

warnings.filterwarnings(
    "ignore",
    message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*",
    category=UserWarning,
)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0

def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0

@dataclass(frozen=True)
class BenchmarkConfig:
    lot_size: int = 600
    physical_batch_size: int = 100

    train_subset_size: int = 1024
    test_subset_size: int = 512
    epochs: int = 3

    learning_rate: float = 0.15
    noise_multiplier: float = 1.0
    max_grad_norm: float = 4.0
    delta: float = 1e-7

    snapped_alpha: float = 1.0
    snapped_gamma_a: float = 0.0
    snapped_gamma_b: float = 0.0
    snapped_mass_threshold: float = 0.99


@dataclass(frozen=True)
class BenchmarkCase:
    label: str
    use_snapped: bool = False
    device: torch.device = torch.device("cpu")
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

    avg_prep_ms: float
    avg_forward_backward_ms: float
    avg_optimizer_step_ms: float
    avg_batch_iter_ms: float
    avg_step_other_ms: float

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


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

class OptimizerStepProfiler:
    def __init__(self, optimizer, device: torch.device):
        self.optimizer = optimizer
        self.clip_times = []
        self.add_noise_times = []
        self.scale_times = []
        self.inner_optimizer_times = []
        self.pending_clip_s = 0.0
        self.pending_add_noise_s = 0.0
        self.pending_scale_s = 0.0
        self.pending_inner_optimizer_s = 0.0
        self.device = device
        self._install()

    def _add_pending_time(self, pending_attr: str, elapsed_s: float) -> None:
        setattr(self, pending_attr, getattr(self, pending_attr) + elapsed_s)

    def _wrap_method(self, method_name, pending_attr):
        original_method = getattr(self.optimizer, method_name)

        def wrapped_method(*args, **kwargs):
            synchronize_if_cuda(self.device)
            start = time.perf_counter()
            try:
                return original_method(*args, **kwargs)
            finally:
                synchronize_if_cuda(self.device)
                self._add_pending_time(pending_attr, time.perf_counter() - start)

        setattr(self.optimizer, method_name, wrapped_method)

    def _wrap_inner_optimizer_step(self):
        original_step = self.optimizer.original_optimizer.step

        def wrapped_step(*args, **kwargs):
            synchronize_if_cuda(self.device)
            start = time.perf_counter()
            try:
                return original_step(*args, **kwargs)
            finally:
                synchronize_if_cuda(self.device)
                self.pending_inner_optimizer_s += time.perf_counter() - start

        self.optimizer.original_optimizer.step = wrapped_step

    def _install(self):
        self._wrap_method("clip_and_accumulate", "pending_clip_s")
        self._wrap_method("add_noise", "pending_add_noise_s")
        self._wrap_method("scale_grad", "pending_scale_s")
        self._wrap_inner_optimizer_step()

    def finish_logical_step(self) -> None:
        self.clip_times.append(self.pending_clip_s)
        self.add_noise_times.append(self.pending_add_noise_s)
        self.scale_times.append(self.pending_scale_s)
        self.inner_optimizer_times.append(self.pending_inner_optimizer_s)

        self.pending_clip_s = 0.0
        self.pending_add_noise_s = 0.0
        self.pending_scale_s = 0.0
        self.pending_inner_optimizer_s = 0.0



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
        train_batch_size=config.lot_size,
        eval_batch_size=config.physical_batch_size,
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

    step_profiler = OptimizerStepProfiler(optimizer, case.device) # Check times inside each step of the optimizer

    epoch_times = []
    step_times = []
    losses = []
    prep_times = []
    forward_backward_times = []
    optimizer_step_times = []
    batch_iter_times = []
    step_other_times = []
    logical_step_start = None
    previous_physical_step_end = None
    logical_prep_s = 0.0
    logical_forward_backward_s = 0.0
    logical_optimizer_step_s = 0.0
    logical_batch_iter_s = 0.0

    model.train()

    total_start = time.perf_counter()

    for _ in range(config.epochs):
        synchronize_if_cuda(case.device)
        epoch_start = time.perf_counter()

        with BatchMemoryManager(
            data_loader=train_loader,
            max_physical_batch_size=config.physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_train_loader:

            for images, labels in memory_safe_train_loader:
                synchronize_if_cuda(case.device)
                physical_step_start = time.perf_counter()

                if logical_step_start is None:
                    logical_step_start = physical_step_start
                elif previous_physical_step_end is not None:
                    logical_batch_iter_s += physical_step_start - previous_physical_step_end

                synchronize_if_cuda(case.device)
                prep_start = time.perf_counter()
                images = images.to(case.device)
                labels = labels.to(case.device)
                optimizer.zero_grad()
                synchronize_if_cuda(case.device)
                logical_prep_s += time.perf_counter() - prep_start

                synchronize_if_cuda(case.device)
                forward_backward_start = time.perf_counter()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                synchronize_if_cuda(case.device)
                logical_forward_backward_s += time.perf_counter() - forward_backward_start

                synchronize_if_cuda(case.device)
                optimizer_step_start = time.perf_counter()
                optimizer.step()
                synchronize_if_cuda(case.device)
                step_end = time.perf_counter()
                logical_optimizer_step_s += step_end - optimizer_step_start
                previous_physical_step_end = step_end

                # Count only real logical DP updates, not skipped physical steps
                if not optimizer._is_last_step_skipped:
                    logical_step_s = step_end - logical_step_start
                    step_times.append(logical_step_s)
                    prep_times.append(logical_prep_s)
                    forward_backward_times.append(logical_forward_backward_s)
                    optimizer_step_times.append(logical_optimizer_step_s)
                    batch_iter_times.append(logical_batch_iter_s)
                    step_other_times.append(
                        logical_step_s
                        - logical_prep_s
                        - logical_forward_backward_s
                        - logical_optimizer_step_s
                        - logical_batch_iter_s
                    )
                    step_profiler.finish_logical_step()
                    logical_step_start = None
                    previous_physical_step_end = None
                    logical_prep_s = 0.0
                    logical_forward_backward_s = 0.0
                    logical_optimizer_step_s = 0.0
                    logical_batch_iter_s = 0.0

                losses.append(loss.item())

        synchronize_if_cuda(case.device)
        epoch_times.append(time.perf_counter() - epoch_start)

    synchronize_if_cuda(case.device)
    total_s = time.perf_counter() - total_start
    test_accuracy = evaluate(model, test_loader, case.device)

    # print(f"\nDebug step times for {case.label}")
    # print([t * 1000 for t in step_times[:10]])
    # print("std all", std(step_times) * 1000)
    # print("std after first", std(step_times[1:]) * 1000)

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

        avg_prep_ms=mean(prep_times) * 1000,
        avg_forward_backward_ms=mean(forward_backward_times) * 1000,
        avg_optimizer_step_ms=mean(optimizer_step_times) * 1000,
        avg_batch_iter_ms=mean(batch_iter_times) * 1000,
        avg_step_other_ms=mean(step_other_times) * 1000,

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
    cases = []

    for workers in worker_options:
        for words_per_batch in words_per_batch_options:
            cases.append(BenchmarkCase(
                    label=f"Snapped using CSPRNG, sampling workers={workers}, buffer words={words_per_batch}",
                    use_snapped=True,   
                    device=device,
                    snapped_parallel_workers=workers,
                    snapped_words_per_batch=words_per_batch,
                ))

    return cases

LABEL_W = 70

RUN_INFO_W = 8 + 1 + 10
EPOCH_W = 8 + 1 + 14 + 1 + 14
STEP_W = 8 + 1 + 11 + 1 + 11 + 1 + 11 + 1 + 11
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
            f"{'steps':^8} {'avg_step_ms':^11} {'std_step_ms':^11} "
            f"{'fb_ms':^11} {'opt_step_ms':^11}",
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
            f"{result.steps:^8} {result.avg_step_ms:^11.3f} "
            f"{result.std_step_ms:^11.3f} "
            f"{result.avg_forward_backward_ms:^11.3f} "
            f"{result.avg_optimizer_step_ms:^11.3f}",
            f"{result.avg_clip_ms:^10.3f} "
            f"{result.avg_add_noise_ms:^10.3f} "
            f"{result.avg_scale_ms:^10.3f} "
            f"{result.avg_inner_optimizer_ms:^13.3f}",
            f"{result.epsilon:^9.4f}",
            f"{result.avg_loss:^10.4f} {result.test_accuracy:^10.4f}",
        ]
    )

    print(row)
    print(
        f"{'':<{LABEL_W}}   step extra: "
        f"prep_ms={result.avg_prep_ms:.3f}, "
        f"batch_iter_ms={result.avg_batch_iter_ms:.3f}, "
        f"other_ms={result.avg_step_other_ms:.3f}"
    )


def print_return_best_snapped(results: list[BenchmarkResult], device_name: str) -> None:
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

    return best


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
        

        # Reset python/cython caches
        clear_sampling_caches()
        shutdown_cpu_pools()

        clear_sampling_caches_cython()
        clear_parallel_caches_cython()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        result = run_case(case, config)
        results.append(result)
        print_result(result)

    best = print_return_best_snapped(results, device.type.upper())

    return results, best


def main() -> None:
    train_subset_size = 60000
    config = BenchmarkConfig(
        lot_size=245,
        physical_batch_size=123,
        delta=1e-7,

        train_subset_size=train_subset_size,
        test_subset_size=10000,
        epochs=2,
        noise_multiplier=2.0,
        max_grad_norm=4.0,
        snapped_alpha=13.0,
        snapped_gamma_a=0.2016536442,
        snapped_gamma_b=0.1091931601,
        snapped_mass_threshold=0.999,
    )

    # [8, 10, 12, 14, 16, 18, 20]
    worker_options = [8, 10, 12, 14, 16, 18, 20]
    # 1 << 13, 1 << 14, 1 << 15,1 << 16, 1 << 17, 1 << 18
    words_per_batch_options = [1 << 13, 1 << 14, 1 << 15,1 << 16, 1 << 17, 1 << 18]

    print(
        f"Benchmark: lot_size={config.lot_size}, "
        f"physical_batch_size={config.physical_batch_size}, "
        f"train_subset_size={config.train_subset_size}, "
        f"test_subset_size={config.test_subset_size}, "
        f"epochs={config.epochs}, "
        f"noise_multiplier={config.noise_multiplier}, "
        f"max_grad_norm={config.max_grad_norm}"
    )

    cpu_device = get_device(use_cpu=True)
    best_runs = []

    _, CPUBest = run_device(
        device=cpu_device,
        config=config,
        worker_options=worker_options,
        words_per_batch_options=words_per_batch_options,
    )

    if torch.cuda.is_available():
        cuda_device = get_device(use_cpu=False)

        _, GPUBest = run_device(
            device=cuda_device,
            config=config,
            worker_options=worker_options,
            words_per_batch_options=words_per_batch_options,
        )
    
    best_runs.append({
        "device": "CPU",
        "result": CPUBest,
    })
    if torch.cuda.is_available():
        best_runs.append({
            "device": "GPU",
            "result": GPUBest,
        })
    
    output_dir = Path("results/compareSpeed")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"speed_{dt.now().strftime('%Y%m%d_%H%M%S')}.json"

    with open(filename, "w") as f:
        json.dump(best_runs, f, indent=2, default=str)


if __name__ == "__main__":
    main()
