"""Differentiable partial-coherence features from normalized spectral covariance."""

import torch
import torch.nn as nn


class FixedDifferentiablePartialCoherence(nn.Module):
    """Convert five-band Hermitian covariance coordinates to partial coherence."""

    def __init__(self, shrinkage: float = 0.15):
        super().__init__()
        self.shrinkage = shrinkage
        self.eps = 1e-12

    def _coords_to_hermitian(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: (B, 5*C*C), with C inferred from the last dimension
        Returns: (B, 5, C, C) complex Hermitian
        """
        B = coords.shape[0]
        if coords.shape[1] % 5:
            raise ValueError(f"Expected five band blocks, got {coords.shape[1]}")
        per_band = coords.shape[1] // 5
        channels = int(per_band**0.5)
        if channels * channels != per_band:
            raise ValueError(f"Per-band coordinate block is not square: {per_band}")
        x = coords.view(B, 5, per_band)
        m = torch.zeros(
            B, 5, channels, channels, dtype=torch.complex64, device=coords.device
        )

        for i in range(channels):
            m[:, :, i, i] = x[:, :, i].to(torch.complex64)

        k = channels
        for i in range(channels):
            for j in range(i + 1, channels):
                z = torch.complex(x[:, :, k], x[:, :, k + 1])
                m[:, :, i, j] = z
                m[:, :, j, i] = torch.conj(z)
                k += 2

        return m

    def forward(self, normalized_covariance: torch.Tensor) -> torch.Tensor:
        """
        Args:
            normalized_covariance: (B, 5*C*C) trace-normalized covariance coordinates
        Returns:
            pcoher: (B, 5*C*(C-1)) partial-coherence features
        """
        B = normalized_covariance.shape[0]
        mats = self._coords_to_hermitian(normalized_covariance)
        channels = mats.shape[-1]

        # Shrink each matrix toward a scaled identity.
        eye = torch.eye(channels, dtype=torch.complex64, device=mats.device)
        eye = eye.unsqueeze(0).unsqueeze(0)
        alpha = self.shrinkage
        regularized = (1.0 - alpha) * mats + alpha * eye / channels

        # Restore Hermitian symmetry after shrinkage.
        regularized = 0.5 * (regularized + torch.conj(regularized.transpose(-2, -1)))

        precision = torch.linalg.inv(regularized)

        # Normalize precision entries by their diagonal terms.
        diag = torch.real(torch.diagonal(precision, dim1=-2, dim2=-1))  # (B, 5, 8)
        diag = torch.clamp(diag, min=self.eps)
        denom = torch.sqrt(diag.unsqueeze(-2) * diag.unsqueeze(-1))  # (B, 5, 8, 8)
        partial = -precision / denom  # (B, 5, 8, 8)

        parts = []
        for i in range(channels):
            for j in range(i + 1, channels):
                parts.append(torch.real(partial[:, :, i, j]).unsqueeze(-1))  # (B, 5, 1)
                parts.append(torch.imag(partial[:, :, i, j]).unsqueeze(-1))  # (B, 5, 1)

        result = torch.cat(parts, dim=-1)
        result = result.reshape(B, -1)

        return result
