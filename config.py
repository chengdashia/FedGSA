from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClientProfile:
    id: str
    samples: int
    local_epochs: int
    cpu_speed: float
    bandwidth_mbps: float
    base_rtt_ms: float = 0.0


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: str
    dataset_root: Path
    model: str
    rounds: int
    clients: tuple[ClientProfile, ...]
    batch_size: int
    test_samples: int
    learning_rate: float
    groups: int
    history_window: int
    device: str = "cpu"


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    if not config_path.exists():
        package_config = Path(__file__).resolve().parent / path
        config_path = package_config if package_config.exists() else config_path
    raw = json.loads(config_path.read_text())
    clients = tuple(
        ClientProfile(
            id=str(item["id"]),
            samples=int(item["samples"]),
            local_epochs=int(item.get("local_epochs", 1)),
            cpu_speed=float(item.get("cpu_speed", 1.0)),
            bandwidth_mbps=float(item.get("bandwidth_mbps", 100.0)),
            base_rtt_ms=float(item.get("base_rtt_ms", 0.0)),
        )
        for item in raw["clients"]
    )
    return ExperimentConfig(
        name=str(raw.get("name", config_path.stem)),
        dataset=str(raw["dataset"]).lower(),
        dataset_root=Path(raw["dataset_root"]),
        model=str(raw["model"]).lower(),
        rounds=int(raw["rounds"]),
        clients=clients,
        batch_size=int(raw.get("batch_size", 32)),
        test_samples=int(raw.get("test_samples", 256)),
        learning_rate=float(raw.get("learning_rate", 0.01)),
        groups=int(raw.get("groups", min(2, len(clients)))),
        history_window=int(raw.get("history_window", 8)),
        device=str(raw.get("device", "cpu")),
    )
