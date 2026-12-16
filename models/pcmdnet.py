"""PC-MDNet temporal encoder and branch-drop fusion head."""

from __future__ import annotations

import torch
import torch.nn as nn

from pipeline import FusionMLP


class MultiResST(nn.Module):
    """Three temporal receptive fields followed by depthwise spatial filtering."""

    def __init__(self, n_classes: int, channels: int = 8):
        super().__init__()
        self.channels = channels
        self.branches = nn.ModuleList()
        for kernel in (25, 51, 101):
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(1, 16, (1, kernel), padding=(0, kernel // 2), bias=False),
                    nn.BatchNorm2d(16),
                    nn.ELU(),
                    nn.Conv2d(16, 16, (channels, 1), groups=16, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ELU(),
                    nn.Conv2d(16, 16, (1, 15), padding=(0, 7), groups=16, bias=False),
                    nn.Conv2d(16, 16, 1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ELU(),
                    nn.AdaptiveAvgPool2d((1, channels)),
                    nn.Dropout(0.25),
                )
            )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(16, 4, 1),
            nn.ReLU(),
            nn.Conv2d(4, 16, 1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(16 * channels * 3),
            nn.Linear(16 * channels * 3, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.classifier = nn.Linear(128, n_classes)

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        features = []
        for branch in self.branches:
            feature = branch(x)
            features.append((feature * self.se(feature)).flatten(1))
        return self.proj(torch.cat(features, dim=1))

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        embedding = self.encoder(x)
        return embedding if return_embedding else self.classifier(embedding)


class BranchDropFusion(FusionMLP):
    """Fusion MLP with independent source-training branch suppression."""

    def __init__(
        self, input_dim: int, n_classes: int, p_st: float = 0.5, p_lp: float = 0.0
    ):
        super().__init__(input_dim, n_classes)
        self.p_st = p_st
        self.p_lp = p_lp
        self.drop_enabled = True

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        if self.training and self.drop_enabled and x.shape[1] >= 256:
            x = x.clone()
            for start, probability in ((0, self.p_st), (128, self.p_lp)):
                if probability > 0:
                    keep = (torch.rand(x.size(0), 1, device=x.device) > probability).to(
                        x.dtype
                    )
                    x[:, start : start + 128] *= keep
        return super().forward(x, return_embedding=return_embedding)
