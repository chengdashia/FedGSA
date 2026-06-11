from __future__ import annotations

import torch
import torch.nn as nn


class SplitPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(state))


def save_policy(path, model: SplitPolicy, state_dim: int, action_dim: int, method: str) -> None:
    torch.save(
        {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "method": method,
            "model_state": model.state_dict(),
        },
        path,
    )


def load_policy(path, state_dim: int, action_dim: int) -> SplitPolicy:
    checkpoint = torch.load(path, map_location="cpu")
    saved_state_dim = int(checkpoint["state_dim"])
    saved_action_dim = int(checkpoint["action_dim"])
    if saved_state_dim != state_dim or saved_action_dim != action_dim:
        raise ValueError(
            f"checkpoint shape mismatch: expected {state_dim}/{action_dim}, "
            f"got {saved_state_dim}/{saved_action_dim}"
        )
    model = SplitPolicy(state_dim, action_dim)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model
