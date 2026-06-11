from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import ExperimentConfig, load_config
from .data import make_loaders
from .methods import load_agent
from .metrics import RoundMetrics, percentile, write_metrics, write_summary
from .models import build_model, last_split_layer, split_model
from .network import delay_seconds, payload_bytes


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run local FedAdapt/FedGSA experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deployment", choices=["local_cluster", "sequential"], default="local_cluster")
    parser.add_argument("--agent-checkpoint", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir / "run.log")
    _set_seed(args.seed)

    logging.info("config=%s method=%s seed=%s", config.name, args.method, args.seed)
    with (output_dir / "config.json").open("w") as handle:
        json.dump(_config_to_json(config), handle, indent=2)

    if args.deployment == "local_cluster":
        from .cluster import run_local_cluster

        rows = run_local_cluster(config, args.method, args.seed, args.agent_checkpoint)
    else:
        rows = run(config, args.method, args.seed, args.agent_checkpoint)
    write_metrics(output_dir / "metrics.csv", rows)
    write_summary(output_dir / "summary.json", config, args.method, args.seed, rows)
    logging.info("finished rounds=%s final_accuracy=%.4f", len(rows), rows[-1].accuracy if rows else 0.0)
    return 0


def run(config: ExperimentConfig, method: str, seed: int, agent_checkpoint: str | None = None) -> list[RoundMetrics]:
    device = torch.device(config.device)
    trainloaders, testloader = make_loaders(config, seed)
    global_model = build_model(config.model, config.dataset).to(device)
    final_layer = last_split_layer(global_model)
    policy = load_agent(config, method, final_layer, seed, agent_checkpoint)
    criterion = nn.CrossEntropyLoss()
    client_stats = [{"recent_latencies": [1.0]} for _ in config.clients]
    history: list[np.ndarray] = []
    metrics: list[RoundMetrics] = []

    for round_idx in range(config.rounds):
        round_start = time.perf_counter()
        decision = policy.decide(round_idx, client_stats, history)
        logging.info("round=%s splits=%s groups=%s", round_idx, decision.split_layers, decision.group_labels)
        base_state = _clone_state(global_model.state_dict())
        client_results = []
        client_compute_total = 0.0
        server_compute_total = 0.0
        communication_delay_total = 0.0
        communication_bytes_total = 0
        activation_bytes_total = 0
        gradient_bytes_total = 0

        for idx, (client, loader, split_layer) in enumerate(zip(config.clients, trainloaders, decision.split_layers)):
            result = _train_client_round(
                config,
                base_state,
                loader,
                split_layer,
                final_layer,
                device,
                criterion,
                client.local_epochs,
                config.learning_rate,
            )
            download_bytes = payload_bytes(base_state)
            upload_bytes = payload_bytes(result["weights"])
            model_comm_delay = delay_seconds(download_bytes + upload_bytes, client.bandwidth_mbps, client.base_rtt_ms)
            split_comm_delay = delay_seconds(result["activation_bytes"] + result["gradient_bytes"], client.bandwidth_mbps, client.base_rtt_ms)
            communication_delay = model_comm_delay + split_comm_delay
            communication_bytes = download_bytes + upload_bytes + result["activation_bytes"] + result["gradient_bytes"]
            effective_latency = result["client_compute_seconds"] / max(client.cpu_speed, 1e-6) + result["server_compute_seconds"] + communication_delay

            client_results.append(
                {
                    "weights": result["weights"],
                    "samples": len(loader.dataset),
                    "effective_latency": effective_latency,
                    "client_compute": result["client_compute_seconds"],
                    "server_compute": result["server_compute_seconds"],
                }
            )
            client_compute_total += result["client_compute_seconds"]
            server_compute_total += result["server_compute_seconds"]
            communication_delay_total += communication_delay
            communication_bytes_total += communication_bytes
            activation_bytes_total += result["activation_bytes"]
            gradient_bytes_total += result["gradient_bytes"]
            client_stats[idx]["recent_latencies"].append(effective_latency)
            client_stats[idx]["recent_latencies"] = client_stats[idx]["recent_latencies"][-config.history_window :]

        aggregated = _fedavg([(item["weights"], item["samples"]) for item in client_results])
        global_model.load_state_dict(aggregated)
        accuracy = _evaluate(global_model, testloader, device)
        client_latencies = [item["effective_latency"] for item in client_results]
        wall_clock = time.perf_counter() - round_start
        max_latency = max(client_latencies, default=0.0)
        fcdg = decision.fcdg
        metrics.append(
            RoundMetrics(
                round=round_idx,
                method=method,
                wall_clock_seconds=wall_clock,
                effective_latency_seconds=max_latency,
                max_client_latency_seconds=max_latency,
                p95_client_latency_seconds=percentile(client_latencies, 0.95),
                communication_delay_seconds=communication_delay_total,
                communication_bytes=communication_bytes_total,
                activation_bytes=activation_bytes_total,
                gradient_bytes=gradient_bytes_total,
                server_compute_seconds=server_compute_total,
                client_compute_seconds=client_compute_total,
                accuracy=accuracy,
                split_layers=",".join(str(value) for value in decision.split_layers),
                group_labels=",".join(str(value) for value in decision.group_labels),
                membership_entropy=fcdg.membership_entropy if fcdg else 0.0,
                group_load_variance=fcdg.group_load_variance if fcdg else 0.0,
                lsas_overhead_seconds=decision.lsas_overhead_seconds,
                fcdg_overhead_seconds=decision.fcdg_overhead_seconds,
            )
        )
        state_snapshot = []
        for client, stat in zip(config.clients, client_stats):
            state_snapshot.extend([1.0 / max(client.cpu_speed, 1e-6), 1.0 / max(client.bandwidth_mbps, 1e-6), float(np.mean(stat["recent_latencies"]))])
        history.append(np.asarray(state_snapshot, dtype=np.float32))
        history = history[-config.history_window :]

    return metrics


def _train_client_round(
    config: ExperimentConfig,
    base_state: OrderedDict,
    loader,
    split_layer: int,
    final_layer: int,
    device: torch.device,
    criterion,
    local_epochs: int,
    lr: float,
) -> dict:
    full = build_model(config.model, config.dataset).to(device)
    full.load_state_dict(base_state)
    if split_layer >= final_layer:
        optimizer = optim.SGD(full.parameters(), lr=lr, momentum=0.9)
        start = time.perf_counter()
        full.train()
        for _ in range(local_epochs):
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                loss = criterion(full(inputs), targets)
                loss.backward()
                optimizer.step()
        return {
            "weights": _clone_state(full.cpu().state_dict()),
            "client_compute_seconds": time.perf_counter() - start,
            "server_compute_seconds": 0.0,
            "activation_bytes": 0,
            "gradient_bytes": 0,
        }

    client_model, server_model = split_model(full.cpu(), split_layer)
    client_model.to(device)
    server_model.to(device)
    client_model.train()
    server_model.train()
    client_optimizer = optim.SGD(client_model.parameters(), lr=lr, momentum=0.9)
    server_optimizer = optim.SGD(server_model.parameters(), lr=lr, momentum=0.9)
    client_compute = 0.0
    server_compute = 0.0
    activation_bytes = 0
    gradient_bytes = 0

    for _ in range(local_epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            client_optimizer.zero_grad()
            server_optimizer.zero_grad()
            client_start = time.perf_counter()
            activations = client_model(inputs)
            activations.retain_grad()
            client_compute += time.perf_counter() - client_start
            activation_bytes += payload_bytes(activations.detach().cpu())

            server_start = time.perf_counter()
            outputs = server_model(activations)
            loss = criterion(outputs, targets)
            loss.backward()
            server_optimizer.step()
            server_compute += time.perf_counter() - server_start
            gradient_bytes += payload_bytes(activations.grad.detach().cpu())

            client_start = time.perf_counter()
            client_optimizer.step()
            client_compute += time.perf_counter() - client_start

    merged = _merge_segment_weights(base_state, client_model.cpu().state_dict(), server_model.cpu().state_dict())
    return {
        "weights": merged,
        "client_compute_seconds": client_compute,
        "server_compute_seconds": server_compute,
        "activation_bytes": activation_bytes,
        "gradient_bytes": gradient_bytes,
    }


def _merge_segment_weights(base_state: OrderedDict, client_state: OrderedDict, server_state: OrderedDict) -> OrderedDict:
    merged = _clone_state(base_state)
    for key, value in client_state.items():
        merged[f"net.{key}"] = value.detach().cpu().clone()
    for key, value in server_state.items():
        merged[f"net.{key}"] = value.detach().cpu().clone()
    return merged


def _fedavg(weighted_states: list[tuple[OrderedDict, int]]) -> OrderedDict:
    total = sum(samples for _, samples in weighted_states)
    averaged = OrderedDict((key, torch.zeros_like(value)) for key, value in weighted_states[0][0].items())
    for state, samples in weighted_states:
        weight = samples / total
        for key, value in state.items():
            if torch.is_floating_point(value):
                averaged[key] += value.detach().cpu() * weight
            else:
                averaged[key] = value.detach().cpu().clone()
    return averaged


def _evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs).argmax(dim=1)
            correct += int((predictions == targets).sum().item())
            total += int(targets.numel())
    return 0.0 if total == 0 else 100.0 * correct / total


def _clone_state(state) -> OrderedDict:
    return OrderedDict((key, value.detach().cpu().clone()) for key, value in state.items())


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _setup_logging(log_path: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )


def _config_to_json(config: ExperimentConfig) -> dict:
    return {
        "name": config.name,
        "dataset": config.dataset,
        "dataset_root": str(config.dataset_root),
        "model": config.model,
        "rounds": config.rounds,
        "clients": [client.__dict__ for client in config.clients],
        "batch_size": config.batch_size,
        "test_samples": config.test_samples,
        "learning_rate": config.learning_rate,
        "groups": config.groups,
        "history_window": config.history_window,
        "device": config.device,
    }


if __name__ == "__main__":
    raise SystemExit(main())
