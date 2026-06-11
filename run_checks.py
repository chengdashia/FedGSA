from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .fcdg import FuzzyClusterDeviceGrouping
from .lsas import LSASEncoder, build_state_features
from .run_experiment import main as run_main
from .train_agent import main as train_main


def main() -> int:
    _check_fcdg()
    _check_lsas()
    _check_smoke()
    _check_train_then_test()
    print("FedGSA checks passed")
    return 0


def _check_fcdg() -> None:
    features = np.array(
        [
            [1.0, 0.4, 0.02, 1.1, 0.1],
            [1.2, 0.5, 0.03, 1.0, 0.2],
            [3.0, 0.8, 0.09, 3.2, 0.4],
            [3.2, 0.7, 0.10, 3.1, 0.3],
        ],
        dtype=np.float64,
    )
    a = FuzzyClusterDeviceGrouping(groups=2, seed=7, max_iter=15).fit(features)
    b = FuzzyClusterDeviceGrouping(groups=2, seed=7, max_iter=15).fit(features)
    assert a.labels.tolist() == b.labels.tolist()
    assert np.allclose(a.memberships, b.memberships)


def _check_lsas() -> None:
    torch.manual_seed(3)
    history = torch.arange(30, dtype=torch.float32).reshape(5, 6) / 30.0
    encoder_a = LSASEncoder(input_dim=6, mode="nystrom", hidden_dim=8, landmarks=2)
    state_a, _ = build_state_features(history[-1], history, encoder_a)
    torch.manual_seed(3)
    encoder_b = LSASEncoder(input_dim=6, mode="nystrom", hidden_dim=8, landmarks=2)
    state_b, _ = build_state_features(history[-1], history, encoder_b)
    assert torch.allclose(state_a, state_b)


def _check_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "classic"
        code = run_main(
            [
                "--config",
                "configs/smoke_vgg5_cifar10.json",
                "--method",
                "classic_fl",
                "--seed",
                "0",
                "--output",
                str(out),
            ]
        )
        assert code == 0
        assert (out / "metrics.csv").exists()
        summary = json.loads((out / "summary.json").read_text())
        assert summary["method"] == "classic_fl"
        assert summary["split_layers"]


def _check_train_then_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "agent.pt"
        code = train_main(
            [
                "--config",
                "configs/smoke_vgg5_cifar10.json",
                "--method",
                "fedgsa_full",
                "--seed",
                "0",
                "--episodes",
                "1",
                "--timesteps",
                "1",
                "--output",
                str(checkpoint),
            ]
        )
        assert code == 0
        assert checkpoint.exists()
        out = Path(tmp) / "trained"
        code = run_main(
            [
                "--config",
                "configs/smoke_vgg5_cifar10.json",
                "--method",
                "fedgsa_full",
                "--seed",
                "0",
                "--agent-checkpoint",
                str(checkpoint),
                "--output",
                str(out),
            ]
        )
        assert code == 0
        assert (out / "metrics.csv").exists()


if __name__ == "__main__":
    raise SystemExit(main())
