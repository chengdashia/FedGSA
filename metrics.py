from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class RoundMetrics:
    round: int
    method: str
    wall_clock_seconds: float
    effective_latency_seconds: float
    max_client_latency_seconds: float
    p95_client_latency_seconds: float
    communication_delay_seconds: float
    communication_bytes: int
    activation_bytes: int
    gradient_bytes: int
    server_compute_seconds: float
    client_compute_seconds: float
    accuracy: float
    split_layers: str
    group_labels: str
    membership_entropy: float
    group_load_variance: float
    lsas_overhead_seconds: float
    fcdg_overhead_seconds: float


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def write_metrics(path: Path, rows: list[RoundMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_summary(path: Path, config, method: str, seed: int, rows: list[RoundMetrics]) -> dict:
    summary = {
        "config": config.name,
        "method": method,
        "seed": seed,
        "rounds": len(rows),
        "final_accuracy": rows[-1].accuracy if rows else 0.0,
        "max_effective_latency_seconds": max((row.effective_latency_seconds for row in rows), default=0.0),
        "mean_effective_latency_seconds": sum(row.effective_latency_seconds for row in rows) / max(1, len(rows)),
        "total_communication_bytes": sum(row.communication_bytes for row in rows),
        "split_layers": [row.split_layers for row in rows],
        "metrics_file": "metrics.csv",
    }
    path.write_text(json.dumps(summary, indent=2))
    return summary
