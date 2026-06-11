from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSASEncoder(nn.Module):
    def __init__(self, input_dim: int, mode: str = "none", hidden_dim: int = 32, landmarks: int = 4) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.mode = mode
        self.landmarks = max(1, landmarks)
        self.gru = nn.GRU(input_dim, input_dim, batch_first=True)
        self.lstm = nn.LSTM(input_dim, input_dim, batch_first=True)
        self.q = nn.Linear(input_dim, hidden_dim, bias=False)
        self.k = nn.Linear(input_dim, hidden_dim, bias=False)
        self.v = nn.Linear(input_dim, input_dim, bias=False)
        self.out = nn.LayerNorm(input_dim)

    def forward(self, current: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 2:
            raise ValueError("history must have shape H x state_dim")
        if self.mode == "none" or history.shape[0] <= 1:
            return current
        if self.mode == "td":
            return self.out(current + (history[-1] - history[-2]))
        if self.mode == "smoothing":
            weights = torch.linspace(1.0, 2.0, history.shape[0], device=history.device)
            ema = (history * weights[:, None]).sum(dim=0) / weights.sum()
            return self.out(0.65 * current + 0.35 * ema)
        if self.mode == "gru":
            encoded, _ = self.gru(history.unsqueeze(0))
            return self.out(current + encoded[0, -1])
        if self.mode == "lstm":
            encoded, _ = self.lstm(history.unsqueeze(0))
            return self.out(current + encoded[0, -1])
        if self.mode == "full_attention":
            q = self.q(current).unsqueeze(0)
            k = self.k(history)
            v = self.v(history)
            weights = F.softmax(q @ k.T / max(1.0, k.shape[-1] ** 0.5), dim=-1)
            return self.out(current + (weights @ v).squeeze(0))
        if self.mode == "nystrom":
            return self.out(current + self._nystrom_context(current, history))
        raise ValueError(f"unsupported LSAS mode: {self.mode}")

    def _nystrom_context(self, current: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        h = history.shape[0]
        m = min(self.landmarks, h)
        segments = torch.tensor_split(history, m, dim=0)
        landmarks = torch.stack([segment.mean(dim=0) for segment in segments])
        q_current = self.q(current).unsqueeze(0)
        k_land = self.k(landmarks)
        v_land = self.v(landmarks)
        weights = F.softmax(q_current @ k_land.T / max(1.0, k_land.shape[-1] ** 0.5), dim=-1)
        return (weights @ v_land).squeeze(0)


def build_state_features(current: torch.Tensor, history: torch.Tensor, encoder: LSASEncoder):
    start = time.perf_counter()
    with torch.no_grad():
        enhanced = encoder(current, history)
    return enhanced, {
        "mode": encoder.mode,
        "history_length": int(history.shape[0]),
        "overhead_seconds": time.perf_counter() - start,
    }
