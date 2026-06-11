import numpy as np
import torch

from fedgsa_local.fcdg import FuzzyClusterDeviceGrouping
from fedgsa_local.lsas import LSASEncoder, build_state_features


def test_fcdg_is_deterministic_for_fixed_profiles():
    features = np.array(
        [
            [1.0, 0.4, 0.02, 1.1, 0.1],
            [1.2, 0.5, 0.03, 1.0, 0.2],
            [3.0, 0.8, 0.09, 3.2, 0.4],
            [3.2, 0.7, 0.10, 3.1, 0.3],
        ],
        dtype=np.float64,
    )
    first = FuzzyClusterDeviceGrouping(groups=2, seed=7, max_iter=15).fit(features)
    second = FuzzyClusterDeviceGrouping(groups=2, seed=7, max_iter=15).fit(features)

    assert first.labels.tolist() == second.labels.tolist()
    assert np.allclose(first.memberships, second.memberships)
    assert first.membership_entropy >= 0.0
    assert first.group_load_variance >= 0.0


def test_lsas_nystrom_encoder_is_deterministic():
    torch.manual_seed(3)
    history = torch.arange(30, dtype=torch.float32).reshape(5, 6) / 30.0
    current = history[-1]

    encoder_a = LSASEncoder(input_dim=6, mode="nystrom", hidden_dim=8, landmarks=2)
    state_a, meta_a = build_state_features(current, history, encoder_a)

    torch.manual_seed(3)
    encoder_b = LSASEncoder(input_dim=6, mode="nystrom", hidden_dim=8, landmarks=2)
    state_b, meta_b = build_state_features(current, history, encoder_b)

    assert state_a.shape == current.shape
    assert torch.allclose(state_a, state_b)
    assert meta_a["mode"] == "nystrom"
    assert meta_b["history_length"] == 5
