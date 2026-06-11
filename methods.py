from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import ExperimentConfig
from .fcdg import FCDGResult, FuzzyClusterDeviceGrouping
from .lsas import LSASEncoder, build_state_features
from .policy import load_policy


METHODS = {
    "classic_fl": {"history": "none", "grouping": "none", "soft": False},
    "fedadapt": {"history": "none", "grouping": "round_robin", "soft": False},
    "fedadapt_td": {"history": "td", "grouping": "round_robin", "soft": False},
    "fedadapt_smoothing": {"history": "smoothing", "grouping": "round_robin", "soft": False},
    "fedadapt_lstm": {"history": "lstm", "grouping": "round_robin", "soft": False},
    "fedadapt_full_attention": {"history": "full_attention", "grouping": "round_robin", "soft": False},
    "fedgsa_fcdg": {"history": "none", "grouping": "fcdg", "soft": False},
    "fedgsa_lsas": {"history": "nystrom", "grouping": "round_robin", "soft": False},
    "fedgsa_hard_fcdg": {"history": "nystrom", "grouping": "fcdg", "soft": False},
    "fedgsa_soft_fcdg": {"history": "nystrom", "grouping": "fcdg", "soft": True},
    "fedgsa_full": {"history": "nystrom", "grouping": "fcdg", "soft": True},
}


@dataclass
class Decision:
    split_layers: list[int]
    group_labels: list[int]
    fcdg: FCDGResult | None
    lsas_overhead_seconds: float
    fcdg_overhead_seconds: float


class HeuristicPolicy:
    """Frozen policy used for local validation; no test-time learning occurs."""

    def __init__(self, config: ExperimentConfig, method: str, last_layer: int, seed: int, checkpoint: str | None = None) -> None:
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        self.config = config
        self.method = method
        self.spec = METHODS[method]
        self.last_layer = last_layer
        self.rng = np.random.default_rng(seed)
        state_dim = len(config.clients) * 3
        self.encoder = LSASEncoder(state_dim, mode=self.spec["history"], hidden_dim=max(8, state_dim), landmarks=2)
        torch.manual_seed(seed)
        self.policy = load_policy(checkpoint, state_dim, config.groups) if checkpoint else None

    def decide(self, round_idx: int, client_stats: list[dict], history: list[np.ndarray]) -> Decision:
        if self.method == "classic_fl":
            return Decision([self.last_layer] * len(self.config.clients), [idx for idx in range(len(self.config.clients))], None, 0.0, 0.0)

        import time

        fcdg_start = time.perf_counter()
        features = self._features(client_stats)
        fcdg = None
        if self.spec["grouping"] == "fcdg":
            fcdg = FuzzyClusterDeviceGrouping(groups=self.config.groups, seed=round_idx).fit(features)
            group_labels = fcdg.labels.tolist()
            memberships = fcdg.memberships
        else:
            group_labels = [idx % self.config.groups for idx in range(len(self.config.clients))]
            memberships = np.eye(self.config.groups)[group_labels]
        fcdg_overhead = time.perf_counter() - fcdg_start

        current = self._state_tensor(client_stats)
        history_matrix = torch.tensor(np.vstack(history + [current.numpy()])[-self.config.history_window :], dtype=torch.float32)
        enhanced, meta = build_state_features(current, history_matrix, self.encoder)
        if self.policy is not None:
            with torch.no_grad():
                group_actions = self.policy(enhanced).detach().cpu().numpy()
        else:
            group_actions = self._group_actions(features, group_labels, enhanced)

        splits = []
        for idx, label in enumerate(group_labels):
            if self.spec["soft"]:
                value = float(np.dot(memberships[idx], group_actions))
            else:
                value = float(group_actions[label])
            splits.append(self._action_to_split(value))
        return Decision(splits, group_labels, fcdg, float(meta["overhead_seconds"]), fcdg_overhead)

    def _features(self, client_stats: list[dict]) -> np.ndarray:
        rows = []
        for stat, client in zip(client_stats, self.config.clients):
            recent = stat.get("recent_latencies", [1.0])
            rows.append(
                [
                    1.0 / max(client.cpu_speed, 1e-6),
                    0.35,
                    1.0 / max(client.bandwidth_mbps, 1e-6),
                    float(np.mean(recent)),
                    float(np.std(recent)),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def _state_tensor(self, client_stats: list[dict]) -> torch.Tensor:
        values = []
        for stat, client in zip(client_stats, self.config.clients):
            recent = stat.get("recent_latencies", [1.0])
            values.extend([1.0 / max(client.cpu_speed, 1e-6), 1.0 / max(client.bandwidth_mbps, 1e-6), float(np.mean(recent))])
        return torch.tensor(values, dtype=torch.float32)

    def _group_actions(self, features: np.ndarray, labels: list[int], enhanced: torch.Tensor) -> np.ndarray:
        actions = np.zeros(self.config.groups, dtype=np.float64)
        signal = float(torch.sigmoid(enhanced.mean()).item())
        for group in range(self.config.groups):
            members = features[np.asarray(labels) == group]
            if len(members) == 0:
                actions[group] = 0.5
                continue
            compute_pressure = members[:, 0].mean()
            network_pressure = members[:, 2].mean()
            action = 0.58 - 0.16 * compute_pressure + 0.018 / max(network_pressure, 1e-6) + 0.04 * signal
            actions[group] = float(np.clip(action, 0.05, 0.95))
        return actions

    def _action_to_split(self, action: float) -> int:
        return max(0, min(self.last_layer, int(round(action * self.last_layer))))


def train_agent(config: ExperimentConfig, method: str):
    """Compatibility hook. Local validation uses frozen policies, not online test-time learning."""
    return {"config": config.name, "method": method, "status": "frozen-heuristic-policy"}


def load_agent(config: ExperimentConfig, method: str, last_layer: int, seed: int, checkpoint: str | None = None) -> HeuristicPolicy:
    return HeuristicPolicy(config, method, last_layer, seed, checkpoint)
