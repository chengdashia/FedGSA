from __future__ import annotations

import pickle


def payload_bytes(message) -> int:
    return len(pickle.dumps(message))


def delay_seconds(byte_count: int, bandwidth_mbps: float, base_rtt_ms: float = 0.0) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    return byte_count * 8.0 / (bandwidth_mbps * 1_000_000.0) + base_rtt_ms / 1000.0
