from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn


class Flatten(nn.Module):
    def forward(self, x):
        return torch.flatten(x, 1)


class VGG5(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Conv2d(3, 16, 3, padding=1)),
                    ("1", nn.ReLU(inplace=True)),
                    ("2", nn.MaxPool2d(2)),
                    ("3", nn.Conv2d(16, 32, 3, padding=1)),
                    ("4", nn.ReLU(inplace=True)),
                    ("5", nn.MaxPool2d(2)),
                    ("6", Flatten()),
                    ("7", nn.Linear(32 * 8 * 8, 64)),
                    ("8", nn.ReLU(inplace=True)),
                    ("9", nn.Linear(64, num_classes)),
                ]
            )
        )

    def forward(self, x):
        return self.net(x)


def num_classes(dataset: str) -> int:
    return 100 if dataset.lower() == "cifar100" else 10


def build_model(model_name: str, dataset: str) -> nn.Module:
    if model_name != "vgg5":
        raise ValueError("FedGSA v0.1 supports vgg5 for executable smoke/quick runs")
    return VGG5(num_classes(dataset))


def split_model(full_model: VGG5, split_layer: int) -> tuple[nn.Module, nn.Module]:
    modules = list(full_model.net._modules.items())
    split_layer = max(0, min(split_layer, len(modules) - 1))
    client = nn.Sequential(OrderedDict((name, copy.deepcopy(module)) for name, module in modules[: split_layer + 1]))
    server = nn.Sequential(OrderedDict((name, copy.deepcopy(module)) for name, module in modules[split_layer + 1 :]))
    return client, server


def last_split_layer(model: nn.Module) -> int:
    return len(model.net) - 1
