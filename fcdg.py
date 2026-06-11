from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FCDGResult:
    labels: np.ndarray
    memberships: np.ndarray
    centers: np.ndarray
    membership_entropy: float
    group_load_variance: float
    objective: float


class FuzzyClusterDeviceGrouping:
    def __init__(
        self,
        groups: int,
        seed: int = 0,
        fuzzifier: float = 2.0,
        balance_weight: float = 0.1,
        max_iter: int = 50,
        tol: float = 1e-5,
    ) -> None:
        if groups < 1:
            raise ValueError("groups must be positive")
        self.groups = groups
        self.seed = seed
        self.fuzzifier = fuzzifier
        self.balance_weight = balance_weight
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, features: np.ndarray) -> FCDGResult:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("features must be a 2D matrix")
        n = x.shape[0]
        groups = min(self.groups, n)
        x_norm = self._standardize(x)
        rng = np.random.default_rng(self.seed)
        centers = x_norm[rng.choice(n, size=groups, replace=False)].copy()
        memberships = np.full((n, groups), 1.0 / groups)
        previous = None

        for _ in range(self.max_iter):
            distances = np.linalg.norm(x_norm[:, None, :] - centers[None, :, :], axis=2)
            distances = np.maximum(distances, 1e-12)
            power = 2.0 / (self.fuzzifier - 1.0)
            ratios = (distances[:, :, None] / distances[:, None, :]) ** power
            memberships = 1.0 / ratios.sum(axis=2)
            weights = memberships ** self.fuzzifier
            centers = (weights.T @ x_norm) / np.maximum(weights.sum(axis=0)[:, None], 1e-12)
            objective = self._objective(x_norm, centers, memberships, x)
            if previous is not None and abs(previous - objective) < self.tol:
                break
            previous = objective

        labels = memberships.argmax(axis=1)
        entropy = float(-(memberships * np.log(np.maximum(memberships, 1e-12))).sum(axis=1).mean())
        projected_load = memberships.T @ x[:, 3]
        variance = float(np.var(projected_load))
        return FCDGResult(labels, memberships, centers, entropy, variance, float(previous or 0.0))

    def _objective(self, x_norm, centers, memberships, raw_features) -> float:
        distances = np.linalg.norm(x_norm[:, None, :] - centers[None, :, :], axis=2) ** 2
        compactness = float(((memberships ** self.fuzzifier) * distances).sum())
        projected_load = memberships.T @ raw_features[:, 3]
        return compactness + self.balance_weight * float(np.var(projected_load))

    @staticmethod
    def _standardize(x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        return (x - mean) / np.maximum(std, 1e-9)
