from __future__ import annotations

import statistics
import time
import warnings

from opacus import PrivacyEngine
import torch
from torch import nn

from OpacusConnector import clear_bit_buffer_cache, make_snapped_privacy_engine
from networkCommon import build_model, evaluate, get_device, load_mnist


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
        )
    else:
        privacy_engine = PrivacyEngine(secure_mode=secure_mode)

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=1.0,
        max_grad_norm=4.0,
        poisson_sampling=True,
        grad_sample_mode="functorch",
    )

    step_times: list[float] = []
    epoch_times: list[float] = []
    losses: list[float] = []
    model.train()

    loop_start = time.perf_counter()
    for _ in range(epochs):
        epoch_start = time.perf_counter()
        for images, labels in train_loader:
            images = images.to(device).requires_grad_(True)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()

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


def main() -> None:
    batch_size = 64
    subset_size = 4096
    test_subset_size = 2048
    epochs = 2
    device = get_device(force_cpu=True)

    scenarios = [
        ("default/secure", False, True),
        ("snapped/secure", True, True),
    ]

    print(
        f"Benchmark on {device.type.upper()}, batch_size={batch_size}, "
        f"train_subset_size={subset_size}, test_subset_size={test_subset_size}, epochs={epochs}"
    )
    print(
        f"{'run':<20} {'epochs':>6} {'steps':>7} {'avg_epoch_s':>12} {'epoch_std_s':>12} {'avg_step_ms':>12} "
        f"{'loop_s':>11} {'epsilon':>9} {'avg_loss':>10} {'test_acc':>10}"
    )

    for label, use_snapped, secure_mode in scenarios:
        result = run_trial(
            label=label,
            use_snapped=use_snapped,
            secure_mode=secure_mode,
            device=device,
            batch_size=batch_size,
            subset_size=subset_size,
            test_subset_size=test_subset_size,
            epochs=epochs,
        )
        print(format_row(result))


if __name__ == "__main__":
    main()
