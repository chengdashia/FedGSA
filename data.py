from __future__ import annotations

from pathlib import Path
import tarfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import ExperimentConfig


def make_loaders(config: ExperimentConfig, seed: int):
    generator = torch.Generator().manual_seed(seed)
    normalize = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)) if config.dataset == "cifar100" else (
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
    )
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*normalize)])
    root = Path(config.dataset_root)
    _ensure_cifar_extracted(root, config.dataset)
    dataset_cls = datasets.CIFAR100 if config.dataset == "cifar100" else datasets.CIFAR10
    trainset = dataset_cls(root=str(root), train=True, download=False, transform=transform)
    testset = dataset_cls(root=str(root), train=False, download=False, transform=transform)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(trainset))
    loaders = []
    cursor = 0
    for client in config.clients:
        selected = indices[cursor : cursor + client.samples]
        cursor += client.samples
        subset = Subset(trainset, selected.tolist())
        loaders.append(DataLoader(subset, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0))
    test_indices = list(range(min(config.test_samples, len(testset))))
    testloader = DataLoader(Subset(testset, test_indices), batch_size=config.batch_size, shuffle=False, num_workers=0)
    return loaders, testloader


def _ensure_cifar_extracted(root: Path, dataset: str) -> None:
    expected = root / ("cifar-100-python" if dataset == "cifar100" else "cifar-10-batches-py")
    if expected.exists():
        return
    archive_name = "cifar-100-python.tar.gz" if dataset == "cifar100" else "cifar-10-python.tar.gz"
    archive = root / dataset.upper() / archive_name
    if not archive.exists():
        archive = root / archive_name
    if archive.exists():
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(root)
