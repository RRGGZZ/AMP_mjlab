"""Replay buffer for single-vector adversarial samples."""

from __future__ import annotations

import numpy as np
import torch


class FeatureReplayBuffer:
    """Fixed-size replay buffer for feature vectors."""

    def __init__(self, feature_dim: int, buffer_size: int, device):
        self.features = torch.zeros(buffer_size, feature_dim, device=device)
        self.buffer_size = int(buffer_size)
        self.device = device
        self.step = 0
        self.num_samples = 0

    def insert(self, features: torch.Tensor, mask: torch.Tensor | None = None):
        if mask is not None:
            features = features[mask]
        if features.numel() == 0:
            return

        features = features.detach().to(self.device)
        num_features = features.shape[0]
        if num_features >= self.buffer_size:
            features = features[-self.buffer_size :]
            num_features = features.shape[0]

        end_idx = self.step + num_features
        if end_idx > self.buffer_size:
            first = self.buffer_size - self.step
            self.features[self.step : self.buffer_size] = features[:first]
            self.features[: end_idx - self.buffer_size] = features[first:]
        else:
            self.features[self.step : end_idx] = features

        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_features) % self.buffer_size

    def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
        if self.num_samples <= 0:
            return
        replace = self.num_samples < mini_batch_size
        for _ in range(num_mini_batch):
            sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size, replace=replace)
            yield self.features[sample_idxs].to(self.device)
