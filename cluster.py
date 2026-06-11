from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import ExperimentConfig
from .data import make_loaders
from .methods import load_agent
from .metrics import RoundMetrics, percentile
from .models import build_model, last_split_layer, split_model
from .network import delay_seconds, payload_bytes
from .run_experiment import _clone_state, _evaluate, _fedavg, _merge_segment_weights, _set_seed


@dataclass
class ClientRuntime:
    client_compute_seconds: float
    server_compute_seconds: float
    activation_bytes: int
    gradient_bytes: int
    communication_delay_seconds: float
    communication_bytes: int
    effective_latency_seconds: float


def run_local_cluster(config: ExperimentConfig, method: str, seed: int, agent_checkpoint: str | None = None) -> list[RoundMetrics]:
    """Run a localhost-style edge server with one process per client.

    Queues are used instead of TCP sockets to keep the local runner portable, but
    messages are still serialized for byte accounting. Split-mode clients send
    detached activations to the server process and receive activation gradients.
    """

    _set_seed(seed)
    ctx = mp.get_context("spawn")
    server_in = ctx.Queue()
    client_queues = {client.id: ctx.Queue() for client in config.clients}
    result_queue = ctx.Queue()
    server = ctx.Process(target=_server_process, args=(config, method, seed, agent_checkpoint, server_in, client_queues, result_queue), name="edge-server")
    clients = [
        ctx.Process(target=_client_process, args=(config, seed, idx, server_in, client_queues[client.id]), name=client.id)
        for idx, client in enumerate(config.clients)
    ]
    server.start()
    for client in clients:
        client.start()
    try:
        result = result_queue.get(timeout=90)
    except queue.Empty as exc:
        for process in clients + [server]:
            if process.is_alive():
                process.terminate()
        raise TimeoutError("local_cluster timed out waiting for server result") from exc
    for client in clients:
        client.join(timeout=10)
        if client.is_alive():
            client.terminate()
            raise TimeoutError(f"client process did not exit: {client.name}")
    server.join(timeout=10)
    if server.is_alive():
        server.terminate()
        raise TimeoutError("server process did not exit")
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result["metrics"]


def _server_process(config: ExperimentConfig, method: str, seed: int, agent_checkpoint: str | None, server_in, client_queues, result_queue) -> None:
    try:
        _set_seed(seed)
        device = torch.device(config.device)
        _, testloader = make_loaders(config, seed)
        criterion = nn.CrossEntropyLoss()
        global_model = build_model(config.model, config.dataset).to(device)
        final_layer = last_split_layer(global_model)
        policy = load_agent(config, method, final_layer, seed, agent_checkpoint)
        client_stats = [{"recent_latencies": [1.0]} for _ in config.clients]
        history: list[np.ndarray] = []
        rows: list[RoundMetrics] = []

        for round_idx in range(config.rounds):
            round_start = time.perf_counter()
            decision = policy.decide(round_idx, client_stats, history)
            base_state = _clone_state(global_model.state_dict())
            server_models: dict[str, nn.Module] = {}
            server_opts: dict[str, optim.Optimizer] = {}
            partial_results = {}
            runtime_by_client: dict[str, ClientRuntime] = {}

            for client, split_layer in zip(config.clients, decision.split_layers):
                if split_layer < final_layer:
                    full = build_model(config.model, config.dataset)
                    full.load_state_dict(base_state)
                    _, server_model = split_model(full, split_layer)
                    server_model.to(device)
                    server_model.train()
                    server_models[client.id] = server_model
                    server_opts[client.id] = optim.SGD(server_model.parameters(), lr=config.learning_rate, momentum=0.9)
                _send(
                    client_queues[client.id],
                    {
                        "type": "ROUND_START",
                        "round": round_idx,
                        "state": base_state,
                        "split_layer": split_layer,
                        "final_layer": final_layer,
                        "method": method,
                    },
                )

            done = 0
            while done < len(config.clients):
                msg = _from_wire(server_in.get())
                msg_type = msg["type"]
                client_id = msg["client_id"]
                if msg_type == "ACTIVATIONS":
                    model = server_models[client_id]
                    opt = server_opts[client_id]
                    activations = msg["activations"].to(device).requires_grad_(True)
                    targets = msg["targets"].to(device)
                    opt.zero_grad()
                    start = time.perf_counter()
                    outputs = model(activations)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    opt.step()
                    compute_seconds = time.perf_counter() - start
                    grad = activations.grad.detach().cpu()
                    _send(client_queues[client_id], {"type": "GRADIENT", "round": round_idx, "grad": grad, "server_compute_seconds": compute_seconds})
                elif msg_type == "CLIENT_DONE":
                    client = _client_by_id(config, client_id)
                    runtime = ClientRuntime(**msg["runtime"])
                    runtime_by_client[client_id] = runtime
                    if msg["split_layer"] < final_layer:
                        merged = _merge_segment_weights(base_state, msg["client_state"], server_models[client_id].cpu().state_dict())
                    else:
                        merged = msg["weights"]
                    partial_results[client_id] = (merged, int(msg["samples"]))
                    stat_idx = _client_index(config, client_id)
                    client_stats[stat_idx]["recent_latencies"].append(runtime.effective_latency_seconds)
                    client_stats[stat_idx]["recent_latencies"] = client_stats[stat_idx]["recent_latencies"][-config.history_window :]
                    done += 1
                else:
                    raise RuntimeError(f"unexpected server message: {msg_type}")

            weighted = [partial_results[client.id] for client in config.clients]
            global_model.load_state_dict(_fedavg(weighted))
            accuracy = _evaluate(global_model, testloader, device)
            runtimes = [runtime_by_client[client.id] for client in config.clients]
            client_latencies = [item.effective_latency_seconds for item in runtimes]
            fcdg = decision.fcdg
            rows.append(
                RoundMetrics(
                    round=round_idx,
                    method=method,
                    wall_clock_seconds=time.perf_counter() - round_start,
                    effective_latency_seconds=max(client_latencies, default=0.0),
                    max_client_latency_seconds=max(client_latencies, default=0.0),
                    p95_client_latency_seconds=percentile(client_latencies, 0.95),
                    communication_delay_seconds=sum(item.communication_delay_seconds for item in runtimes),
                    communication_bytes=sum(item.communication_bytes for item in runtimes),
                    activation_bytes=sum(item.activation_bytes for item in runtimes),
                    gradient_bytes=sum(item.gradient_bytes for item in runtimes),
                    server_compute_seconds=sum(item.server_compute_seconds for item in runtimes),
                    client_compute_seconds=sum(item.client_compute_seconds for item in runtimes),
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
            logging.info("cluster round=%s split=%s accuracy=%.4f", round_idx, decision.split_layers, accuracy)

        for client in config.clients:
            _send(client_queues[client.id], {"type": "FINISH"})
        result_queue.put({"metrics": rows})
    except BaseException as exc:  # noqa: BLE001 - process boundary needs serialization
        result_queue.put({"error": repr(exc)})


def _client_process(config: ExperimentConfig, seed: int, client_idx: int, server_in, inbox) -> None:
    _set_seed(seed + client_idx)
    device = torch.device(config.device)
    trainloaders, _ = make_loaders(config, seed)
    loader = trainloaders[client_idx]
    client = config.clients[client_idx]
    criterion = nn.CrossEntropyLoss()
    while True:
        msg = _from_wire(inbox.get())
        if msg["type"] == "FINISH":
            return
        if msg["type"] != "ROUND_START":
            raise RuntimeError(f"unexpected client message: {msg['type']}")
        runtime, payload = _run_client_round(config, client_idx, msg, loader, device, criterion, server_in, inbox)
        payload["runtime"] = runtime.__dict__
        _send(server_in, payload)


def _run_client_round(config, client_idx, msg, loader, device, criterion, server_in, inbox):
    client = config.clients[client_idx]
    full = build_model(config.model, config.dataset)
    full.load_state_dict(msg["state"])
    final_layer = int(msg["final_layer"])
    split_layer = int(msg["split_layer"])
    if split_layer >= final_layer:
        model = full.to(device)
        model.train()
        opt = optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9)
        start = time.perf_counter()
        for _ in range(client.local_epochs):
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                opt.zero_grad()
                loss = criterion(model(inputs), targets)
                loss.backward()
                opt.step()
        client_compute = time.perf_counter() - start
        weights = _clone_state(model.cpu().state_dict())
        model_bytes = payload_bytes(msg["state"]) + payload_bytes(weights)
        comm_delay = delay_seconds(model_bytes, client.bandwidth_mbps, client.base_rtt_ms)
        runtime = ClientRuntime(client_compute / max(client.cpu_speed, 1e-6), 0.0, 0, 0, comm_delay, model_bytes, client_compute / max(client.cpu_speed, 1e-6) + comm_delay)
        return runtime, {"type": "CLIENT_DONE", "client_id": client.id, "split_layer": split_layer, "weights": weights, "samples": len(loader.dataset)}

    client_model, _ = split_model(full, split_layer)
    client_model.to(device)
    client_model.train()
    opt = optim.SGD(client_model.parameters(), lr=config.learning_rate, momentum=0.9)
    client_compute = 0.0
    server_compute = 0.0
    activation_bytes = 0
    gradient_bytes = 0
    for _ in range(client.local_epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            opt.zero_grad()
            start = time.perf_counter()
            activations = client_model(inputs)
            activations.retain_grad()
            client_compute += time.perf_counter() - start
            act_cpu = activations.detach().cpu()
            activation_bytes += payload_bytes(act_cpu)
            _send(server_in, {"type": "ACTIVATIONS", "client_id": client.id, "round": msg["round"], "activations": act_cpu, "targets": targets.detach().cpu()})
            grad_msg = _from_wire(inbox.get())
            if grad_msg["type"] != "GRADIENT":
                raise RuntimeError(f"expected GRADIENT, got {grad_msg['type']}")
            server_compute += float(grad_msg["server_compute_seconds"])
            grad = grad_msg["grad"].to(device)
            gradient_bytes += payload_bytes(grad_msg["grad"])
            start = time.perf_counter()
            activations.backward(grad)
            opt.step()
            client_compute += time.perf_counter() - start
    client_state = _clone_state(client_model.cpu().state_dict())
    model_bytes = payload_bytes(msg["state"]) + payload_bytes(client_state)
    comm_bytes = model_bytes + activation_bytes + gradient_bytes
    comm_delay = delay_seconds(comm_bytes, client.bandwidth_mbps, client.base_rtt_ms)
    effective = client_compute / max(client.cpu_speed, 1e-6) + server_compute + comm_delay
    runtime = ClientRuntime(client_compute / max(client.cpu_speed, 1e-6), server_compute, activation_bytes, gradient_bytes, comm_delay, comm_bytes, effective)
    return runtime, {"type": "CLIENT_DONE", "client_id": client.id, "split_layer": split_layer, "client_state": client_state, "samples": len(loader.dataset)}


def _send(outbox, message):
    outbox.put(_to_wire(message))


def _to_wire(value):
    if isinstance(value, torch.Tensor):
        return {
            "__tensor__": True,
            "dtype": str(value.detach().cpu().numpy().dtype),
            "array": value.detach().cpu().numpy(),
        }
    if isinstance(value, OrderedDict):
        return {"__ordered_dict__": True, "items": [(key, _to_wire(item)) for key, item in value.items()]}
    if isinstance(value, dict):
        return {key: _to_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_wire(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_wire(item) for item in value)
    return value


def _from_wire(value):
    if isinstance(value, dict) and value.get("__tensor__"):
        return torch.from_numpy(value["array"]).clone()
    if isinstance(value, dict) and value.get("__ordered_dict__"):
        return OrderedDict((key, _from_wire(item)) for key, item in value["items"])
    if isinstance(value, dict):
        return {key: _from_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_wire(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_from_wire(item) for item in value)
    return value


def _client_by_id(config: ExperimentConfig, client_id: str):
    return config.clients[_client_index(config, client_id)]


def _client_index(config: ExperimentConfig, client_id: str) -> int:
    for idx, client in enumerate(config.clients):
        if client.id == client_id:
            return idx
    raise KeyError(client_id)
