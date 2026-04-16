from __future__ import annotations

import types
import statistics
import time
import warnings

import torch
from torch import nn

from OpacusConnector import (
    clear_bit_buffer_cache,
    make_default_privacy_engine,
    make_snapped_privacy_engine,
)
from networkCommon import build_model, evaluate, get_device, load_mnist


class OptimizerStepProfiler:
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.clip_times: list[float] = []
        self.add_noise_times: list[float] = []
        self.scale_times: list[float] = []
        self.optimizer_step_times: list[float] = []
        self._install()

    def _time_call(self, name: str, original):
        times = getattr(self, f"{name}_times")

        def wrapped(instance, *args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times.append(time.perf_counter() - start)

        return wrapped

    def _install(self) -> None:
        self.optimizer.clip_and_accumulate = types.MethodType(
            self._time_call("clip", self.optimizer.clip_and_accumulate),
            self.optimizer,
        )
        self.optimizer.add_noise = types.MethodType(
            self._time_call("add_noise", self.optimizer.add_noise),
            self.optimizer,
        )
        self.optimizer.scale_grad = types.MethodType(
            self._time_call("scale", self.optimizer.scale_grad),
            self.optimizer,
        )
        self.optimizer.original_optimizer.step = types.MethodType(
            self._time_call("optimizer_step", self.optimizer.original_optimizer.step),
            self.optimizer.original_optimizer,
        )


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def run_trial(
    *,
    label: str,
    use_snapped: bool,
    secure_mode: bool,
    device: torch.device,
    batch_size: int,
    subset_size: int,
    test_subset_size: int,
    epochs: int,
    deterministic_secure_seed: int | None = None,
    snapped_parallel_workers: int | None = None,
    snapped_words_per_batch: int = 1 << 16,
) -> dict[str, float | str]:
    torch.manual_seed(0)
    clear_bit_buffer_cache()
    train_loader, test_loader = load_mnist(
        train_batch_size=batch_size,
        eval_batch_size=batch_size,
        train_subset_size=subset_size,
        test_subset_size=test_subset_size,
    )
    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    criterion = nn.CrossEntropyLoss()

    if use_snapped:
        privacy_engine = make_snapped_privacy_engine(
            alpha=1.0,
            secure_mode=secure_mode,
            use_gpu_bitbuffer=device.type == "cuda",
            deterministic_secure_seed=deterministic_secure_seed,
            cpu_parallel_workers=snapped_parallel_workers,
            words_per_batch=snapped_words_per_batch,
        )
    else:
        privacy_engine = make_default_privacy_engine(
            secure_mode=secure_mode,
            deterministic_secure_seed=deterministic_secure_seed,
        )

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=1.0,
        max_grad_norm=4.0,
        poisson_sampling=True,
        grad_sample_mode="functorch",
    )
    step_profiler = OptimizerStepProfiler(optimizer)

    step_times: list[float] = []
    epoch_times: list[float] = []
    losses: list[float] = []
    forward_times: list[float] = []
    backward_times: list[float] = []
    model.train()

    loop_start = time.perf_counter()
    for _ in range(epochs):
        epoch_start = time.perf_counter()
        for images, labels in train_loader:
            images = images.to(device).requires_grad_(True)
            labels = labels.to(device)

            optimizer.zero_grad()
            forward_start = time.perf_counter()
            logits = model(images)
            loss = criterion(logits, labels)
            forward_times.append(time.perf_counter() - forward_start)

            backward_start = time.perf_counter()
            loss.backward()
            backward_times.append(time.perf_counter() - backward_start)

            step_start = time.perf_counter()
            optimizer.step()
            step_times.append(time.perf_counter() - step_start)
            losses.append(loss.item())
        epoch_times.append(time.perf_counter() - epoch_start)
    loop_seconds = time.perf_counter() - loop_start

    test_accuracy = evaluate(model, test_loader, device)

    return {
        "label": label,
        "epochs": len(epoch_times),
        "steps": len(step_times),
        "avg_epoch_s": _mean(epoch_times),
        "epoch_std_s": _stdev(epoch_times),
        "avg_step_ms": _mean(step_times) * 1000,
        "step_std_ms": _stdev(step_times) * 1000,
        "loop_seconds": loop_seconds,
        "avg_loss": _mean(losses),
        "test_accuracy": test_accuracy,
        "epsilon": privacy_engine.get_epsilon(delta=1e-5),
        "avg_forward_ms": _mean(forward_times) * 1000,
        "avg_backward_ms": _mean(backward_times) * 1000,
        "avg_clip_ms": _mean(step_profiler.clip_times) * 1000,
        "avg_add_noise_ms": _mean(step_profiler.add_noise_times) * 1000,
        "avg_scale_ms": _mean(step_profiler.scale_times) * 1000,
        "avg_opt_step_ms": _mean(step_profiler.optimizer_step_times) * 1000,
    }


def format_row(result: dict[str, float | str]) -> str:
    return (
        f"{result['label']:<20} "
        f"{int(result['epochs']):>6} "
        f"{int(result['steps']):>7} "
        f"{result['avg_epoch_s']:>12.3f} "
        f"{result['epoch_std_s']:>12.3f} "
        f"{result['avg_step_ms']:>12.3f} "
        f"{result['loop_seconds']:>11.3f} "
        f"{result['epsilon']:>9.4f} "
        f"{result['avg_loss']:>10.4f} "
        f"{result['test_accuracy']:>10.4f}"
    )


def format_breakdown(result: dict[str, float | str]) -> str:
    return (
        f"  breakdown(ms/step): forward={result['avg_forward_ms']:.3f} "
        f"backward={result['avg_backward_ms']:.3f} "
        f"clip={result['avg_clip_ms']:.3f} "
        f"add_noise={result['avg_add_noise_ms']:.3f} "
        f"scale={result['avg_scale_ms']:.3f} "
        f"optimizer={result['avg_opt_step_ms']:.3f}"
    )


def print_table_header() -> None:
    print(
        f"{'run':<20} {'epochs':>6} {'steps':>7} {'avg_epoch_s':>12} {'epoch_std_s':>12} {'avg_step_ms':>12} "
        f"{'loop_s':>11} {'epsilon':>9} {'avg_loss':>10} {'test_acc':>10}"
    )


def print_section(title: str) -> None:
    print()
    print(title)
    print_table_header()


def summarize_best(title: str, results: list[dict[str, float | str]]) -> None:
    snapped_results = [
        result for result in results
        if str(result["label"]).startswith("snapped/")
    ]
    if not snapped_results:
        return

    best = min(snapped_results, key=lambda result: float(result["avg_step_ms"]))
    print()
    print(
        f"Best {title}: {best['label']} "
        f"(avg_step_ms={best['avg_step_ms']:.3f}, "
        f"add_noise_ms={best['avg_add_noise_ms']:.3f}, "
        f"test_acc={best['test_accuracy']:.4f})"
    )


def main() -> None:
    batch_size = 64
    subset_size = 1024  
    test_subset_size = 512
    epochs = 2
    deterministic_secure_seed = 1234
    snapped_parallel_workers_options = [1, 2, 4, 6, 8]
    snapped_words_per_batch_options = [1 << 12, 1 << 14, 1 << 16]
    
    print(
        f"Benchmark, batch_size={batch_size}, "
        f"train_subset_size={subset_size}, test_subset_size={test_subset_size}, epochs={epochs}"
    )

    cpu_scenarios = [
        ("default/secure", False, True, False, 1 << 16, 1),
        *[
            (
                f"snapped/x{snapped_parallel_workers}/w{words_per_batch}",
                True,
                True,
                False,
                words_per_batch,
                snapped_parallel_workers
            )
            for snapped_parallel_workers in snapped_parallel_workers_options
            for words_per_batch in snapped_words_per_batch_options
        ],
    ]

    print_section("CPU")
    cpu_results: list[dict[str, float | str]] = []
    for label, use_snapped, secure_mode, use_gpu, snapped_words_per_batch, snapped_parallel_workers in cpu_scenarios:
        result = run_trial(
            label=label,
            use_snapped=use_snapped,
            secure_mode=secure_mode,
            device=get_device(force_cpu=True),
            batch_size=batch_size,
            subset_size=subset_size,
            test_subset_size=test_subset_size,
            epochs=epochs,
            deterministic_secure_seed=deterministic_secure_seed,
            snapped_parallel_workers=snapped_parallel_workers,
            snapped_words_per_batch=snapped_words_per_batch,
        )
        cpu_results.append(result)
        print(format_row(result))
        print(format_breakdown(result))
    summarize_best("CPU", cpu_results)

    if torch.cuda.is_available():
        gpu_scenarios = [
            ("default/secure", False, True, True, 1 << 16, 1),
            *[
                (
                    f"snapped/x{snapped_parallel_workers}/w{words_per_batch}",
                    True,
                    True,
                    True,
                    words_per_batch,
                    snapped_parallel_workers
                )
                for snapped_parallel_workers in snapped_parallel_workers_options
                for words_per_batch in snapped_words_per_batch_options
            ],
        ]

        print_section("CUDA")
        gpu_results: list[dict[str, float | str]] = []
        for label, use_snapped, secure_mode, use_gpu, snapped_words_per_batch, snapped_parallel_workers in gpu_scenarios:
            device = get_device()
            if device.type != "cuda":
                warnings.warn(
                    f"GPU requested for scenario '{label}' but no CUDA device found. Running on CPU instead."
                )
            result = run_trial(
                label=label,
                use_snapped=use_snapped,
                secure_mode=secure_mode,
                device=device,
                batch_size=batch_size,
                subset_size=subset_size,
                test_subset_size=test_subset_size,
                epochs=epochs,
                deterministic_secure_seed=deterministic_secure_seed,
                snapped_parallel_workers=snapped_parallel_workers,
                snapped_words_per_batch=snapped_words_per_batch,
            )
            gpu_results.append(result)
            print(format_row(result))
            print(format_breakdown(result))
        summarize_best("CUDA", gpu_results)


if __name__ == "__main__":
    main()
