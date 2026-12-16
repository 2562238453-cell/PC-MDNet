"""Shared fusion classifier used by PC-MDNet."""

from __future__ import annotations

import torch
import torch.nn as nn


class FusionMLP(nn.Module):
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        embedding = self.encoder(x)
        if return_embedding:
            return embedding
        return self.classifier(embedding)
