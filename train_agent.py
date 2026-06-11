from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from .config import load_config
from .fcdg import FuzzyClusterDeviceGrouping
from .lsas import LSASEncoder, build_state_features
from .methods import METHODS
from .policy import SplitPolicy, save_policy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a local split policy checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--timesteps", type=int, default=10)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.method not in METHODS or args.method == "classic_fl":
        raise ValueError("train_agent supports adaptive split methods only")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    state_dim = len(config.clients) * 3
    action_dim = config.groups
    policy = SplitPolicy(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=3e-3)
    encoder = LSASEncoder(state_dim, mode=METHODS[args.method]["history"], hidden_dim=max(8, state_dim), landmarks=2)
    rewards = []
    rng = np.random.default_rng(args.seed)

    for episode in range(args.episodes):
        history = []
        log_probs = []
        episode_rewards = []
        recent = np.ones(len(config.clients), dtype=np.float32)
        for step in range(args.timesteps):
            features = _features(config, recent, rng, step)
            labels, memberships = _groups(config, args.method, features, step)
            state_np = _state(config, recent)
            current = torch.tensor(state_np, dtype=torch.float32)
            history_tensor = torch.tensor(np.vstack(history + [state_np])[-config.history_window :], dtype=torch.float32)
            enhanced, _ = build_state_features(current, history_tensor, encoder)
            mean = policy(enhanced)
            dist = torch.distributions.Normal(mean, torch.full_like(mean, 0.12))
            action = torch.clamp(dist.rsample(), 0.02, 0.98)
            log_probs.append(dist.log_prob(action).sum())
            split_layers = _actions_to_splits(action.detach().numpy(), labels, memberships, METHODS[args.method]["soft"], last_layer=9)
            latencies = np.array([_latency(config.clients[idx], split_layers[idx]) for idx in range(len(config.clients))], dtype=np.float32)
            reward = -float(latencies.max())
            episode_rewards.append(reward)
            recent = 0.7 * recent + 0.3 * latencies
            history.append(state_np)
        returns = _discounted(episode_rewards, gamma=0.9)
        loss = -torch.stack([lp * ret for lp, ret in zip(log_probs, returns)]).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        rewards.append(float(np.mean(episode_rewards)))

    save_policy(out, policy, state_dim, action_dim, args.method)
    metrics_path = out.with_suffix(".training.json")
    metrics_path.write_text(json.dumps({"method": args.method, "episodes": args.episodes, "mean_reward": rewards}, indent=2))
    print(f"saved agent checkpoint: {out}")
    print(f"saved training trace: {metrics_path}")
    return 0


def _features(config, recent, rng, step):
    rows = []
    for idx, client in enumerate(config.clients):
        bandwidth_jitter = 1.0 + 0.15 * np.sin(step + idx) + rng.normal(0.0, 0.02)
        inv_bandwidth = 1.0 / max(client.bandwidth_mbps * bandwidth_jitter, 1e-6)
        rows.append([1.0 / max(client.cpu_speed, 1e-6), 0.35, inv_bandwidth, recent[idx], 0.05 * recent[idx]])
    return np.asarray(rows, dtype=np.float64)


def _groups(config, method, features, step):
    if METHODS[method]["grouping"] == "fcdg":
        result = FuzzyClusterDeviceGrouping(config.groups, seed=step).fit(features)
        return result.labels.tolist(), result.memberships
    labels = [idx % config.groups for idx in range(len(config.clients))]
    return labels, np.eye(config.groups)[labels]


def _state(config, recent):
    values = []
    for client, latency in zip(config.clients, recent):
        values.extend([1.0 / max(client.cpu_speed, 1e-6), 1.0 / max(client.bandwidth_mbps, 1e-6), float(latency)])
    return np.asarray(values, dtype=np.float32)


def _actions_to_splits(actions, labels, memberships, soft, last_layer):
    splits = []
    for idx, label in enumerate(labels):
        value = float(np.dot(memberships[idx], actions)) if soft else float(actions[label])
        splits.append(max(0, min(last_layer, int(round(value * last_layer)))))
    return splits


def _latency(client, split_layer):
    local_fraction = split_layer / 9.0
    client_compute = (0.12 + 0.8 * local_fraction) / max(client.cpu_speed, 1e-6)
    server_compute = 0.18 * (1.0 - local_fraction)
    comm = (0.5 + 2.0 * (1.0 - local_fraction)) / max(client.bandwidth_mbps, 1e-6)
    return client_compute + server_compute + comm + client.base_rtt_ms / 1000.0


def _discounted(rewards, gamma):
    out = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        out.append(running)
    out = list(reversed(out))
    tensor = torch.tensor(out, dtype=torch.float32)
    if tensor.numel() < 2:
        return tensor - tensor.mean()
    return (tensor - tensor.mean()) / (tensor.std(unbiased=False) + 1e-6)


if __name__ == "__main__":
    raise SystemExit(main())
