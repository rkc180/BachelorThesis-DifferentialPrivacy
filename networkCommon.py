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
        nn.Linear(28 * 28, 1000),
        nn.ReLU(),
        nn.Linear(1000, 10)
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
