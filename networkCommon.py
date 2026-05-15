from __future__ import annotations

from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    # return nn.Sequential(
    #     nn.Flatten(),
    #     nn.Linear(28 * 28, 512),
    #     nn.ReLU(),
    #     nn.Linear(512, 256),
    #     nn.ReLU(),
    #     nn.Linear(256, 128),
    #     nn.ReLU(),
    #     nn.Linear(128, 10),
    # )


def get_device(use_cpu: bool = False) -> torch.device:
    return torch.device("cpu") if use_cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_mnist(
    train_batch_size: int,
    eval_batch_size: int,
    train_subset_size: int | None = None,
    test_subset_size: int | None = None,
):
    data_root_path = Path(__file__).resolve().parent / "data"
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=data_root_path,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_root_path,
        train=False,
        download=True,
        transform=transform,
    )

    if train_subset_size is not None:
        train_dataset = Subset(train_dataset, range(train_subset_size))
    if test_subset_size is not None:
        test_dataset = Subset(test_dataset, range(test_subset_size))

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False)
    return train_loader, test_loader


def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return correct / total if total else 0.0 # return the accuracy, or 0.0 if there are no samples since accuracy can be computed


def run_private_training(
    *,
    privacy_engine,
    num_epochs: int = 3,
    max_steps_per_epoch: int = 150,
    train_batch_size: int = 64,
    eval_batch_size: int = 128,
    learning_rate: float = 0.05,
    noise_multiplier: float = 1.0,
    max_grad_norm: float = 4.0,
) -> None:
    device = get_device()
    train_loader, test_loader = load_mnist(
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
    )

    print(f"device={device.type}")

    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        poisson_sampling=True,
        grad_sample_mode="functorch",
    )

    model.train()
    global_step = 0
    step_times: list[float] = []
    epoch_times: list[float] = []
    loop_start = time.perf_counter()
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()
        for step, (images, labels) in enumerate(train_loader, start=1):
            # Opacus' per-sample gradient hooks behave more cleanly when the forward
            # inputs participate in autograd.
            images = images.to(device).requires_grad_(True)
            labels = labels.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_start = time.perf_counter()
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - step_start)

            global_step += 1
            if step % 20 == 0 or step == 1 or step == max_steps_per_epoch:
                print(
                    f"epoch={epoch} step={step} global_step={global_step} "
                    f"loss={loss.item():.4f} "
                    f"step_ms={step_times[-1] * 1000:.3f}"
                )
            if step >= max_steps_per_epoch:
                break
        epoch_duration = time.perf_counter() - epoch_start
        epoch_times.append(epoch_duration)
        print(
            f"epoch={epoch} duration_s={epoch_duration:.3f} "
            f"avg_step_ms={_mean(step_times) * 1000:.3f}"
        )

    loop_seconds = time.perf_counter() - loop_start

    epsilon = privacy_engine.get_epsilon(delta=1e-5)
    accuracy = evaluate(model, test_loader, device)

    print(
        f"timing avg_epoch_s={_mean(epoch_times):.3f} "
        f"epoch_std_s={_stdev(epoch_times):.3f} "
        f"avg_step_ms={_mean(step_times) * 1000:.3f} "
        f"step_std_ms={_stdev(step_times) * 1000:.3f} "
        f"loop_s={loop_seconds:.3f}"
    )
    print(f"epsilon={epsilon:.4f} delta=1e-5")
    print(f"test_accuracy={accuracy:.4f}")
