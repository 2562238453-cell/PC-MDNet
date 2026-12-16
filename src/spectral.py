"""Learnable spectral encoder with Gaussian frequency masks and pooled features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftSpectralMask(nn.Module):
    """K learnable Gaussian masks applied to rFFT spectrum.
    M_k(f) = exp(-(f - mu_k)^2 / (2 * sigma_k^2))
    mu_k, sigma_k are nn.Parameters.
    """

    def __init__(
        self,
        n_masks: int = 32,
        n_freqs: int = 301,
        fs: float = 200.0,
        f_init: list[float] | None = None,
        f_min: float = 1.0,
    ):
        super().__init__()
        self.n_masks = n_masks
        self.f_min = f_min
        self.f_max = fs / 2 - 1

        # Frequency grid
        freqs = torch.linspace(0, fs / 2, n_freqs)
        self.register_buffer("freqs", freqs)

        # Raw parameters (unconstrained → sigmoid-mapped)
        if f_init is not None and len(f_init) > 0:
            repeats = (n_masks + len(f_init) - 1) // len(f_init)
            f_initial = torch.tensor(f_init * repeats, dtype=torch.float32)[:n_masks]
        else:
            f_initial = torch.logspace(
                math.log10(f_min), math.log10(self.f_max), n_masks
            )
        f_initial = f_initial.clamp(f_min, self.f_max)

        self._mu_raw = nn.Parameter(self._to_raw(f_initial, f_min, self.f_max))
        self._sigma_raw = nn.Parameter(torch.zeros(n_masks))  # log(sigma*10)

    @staticmethod
    def _to_raw(x, lo, hi):
        y = (x - lo) / (hi - lo + 1e-8)
        return torch.logit(y.clamp(1e-6, 1 - 1e-6))

    def get_mu(self) -> torch.Tensor:
        return self.f_min + (self.f_max - self.f_min) * torch.sigmoid(self._mu_raw)

    def get_sigma(self) -> torch.Tensor:
        return F.softplus(self._sigma_raw) + 0.2  # min ~0.2 Hz bandwidth

    def forward(self) -> torch.Tensor:
        """Returns: (n_masks, n_freqs) soft mask matrix."""
        mu = self.get_mu().unsqueeze(1)  # (K, 1)
        sigma = self.get_sigma().unsqueeze(1)  # (K, 1)
        f = self.freqs.unsqueeze(0)  # (1, F)
        masks = torch.exp(-0.5 * ((f - mu) / (sigma + 1e-8)) ** 2)  # (K, F)
        masks = masks / (masks.sum(dim=-1, keepdims=True) + 1e-8)  # normalize
        return masks

    def get_separation_loss(self, temperature: float = 2.0) -> torch.Tensor:
        """Small penalty to prevent masks from collapsing to same frequency."""
        mu = self.get_mu()
        diffs = mu.unsqueeze(0) - mu.unsqueeze(1)  # (K, K)
        loss = torch.exp(-torch.abs(diffs) / temperature).sum() - self.n_masks
        return loss / self.n_masks


class SpectralStatisticalEncoder(nn.Module):
    """
    rFFT → learnable soft masks → differentiable statistical pooling → gating → embedding.
    """

    def __init__(
        self,
        n_channels: int = 8,
        n_masks: int = 32,
        n_classes: int = 15,
        embed_dim: int = 128,
        fs: float = 200.0,
        f_init: list[float] | None = None,
        n_fft: int = 600,
        use_harmonic: bool = True,
        use_snr: bool = True,
        use_freq_gate: bool = True,
        use_ch_gate: bool = True,
        use_stat_gate: bool = True,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_masks = n_masks
        self.n_freqs = n_fft // 2 + 1  # rFFT bins
        self.fs = fs

        # Soft spectral masks
        self.masks = SoftSpectralMask(n_masks, self.n_freqs, fs, f_init)

        # Feature flags
        self.use_harmonic = use_harmonic
        self.use_snr = use_snr
        self.use_freq_gate = use_freq_gate
        self.use_ch_gate = use_ch_gate
        self.use_stat_gate = use_stat_gate

        # Harmonic groups for SSVEP
        self.n_harmonic_groups = n_masks // 3 if use_harmonic else 0

        # Frequency gate (1D input → attention over masks)
        self.freq_gate = nn.Sequential(
            nn.Linear(n_masks, n_masks // 2),
            nn.ReLU(),
            nn.Linear(n_masks // 2, n_masks),
            nn.Sigmoid(),
        )

        # Channel gate
        self.ch_gate = nn.Sequential(
            nn.Linear(n_channels, n_channels // 2),
            nn.ReLU(),
            nn.Linear(n_channels // 2, n_channels),
            nn.Sigmoid(),
        )

        # Statistic gate (over 3 types)
        self.stat_gate = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
            nn.Softmax(dim=-1),
        )

        # Embedding (adaptive input dim based on enabled features)
        n_stat_types = 1 + int(use_harmonic) + int(use_snr)
        self._feat_dim = n_channels * n_masks * n_stat_types

        self.embedding = nn.Sequential(
            nn.Linear(self._feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, embed_dim),
        )

        self.classifier = nn.Linear(embed_dim, n_classes)

    def _compute_log_power(
        self, spec: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        """spec: (B, C, F), masks: (K, F) → log_power: (B, C, K)"""
        power = spec.abs() ** 2  # (B, C, F)
        # Apply masks
        masked = torch.einsum("bcf,kf->bck", power, masks)  # (B, C, K)
        # Log
        return torch.log1p(masked)  # (B, C, K)

    def _compute_harmonic_ratios(self, log_power: torch.Tensor) -> torch.Tensor:
        """Use neighboring mask pairs as proxy for fundamental-harmonic ratios.
        log_power: (B, C, K)
        Returns: (B, C, K//3) harmonic features
        """
        B, C, K = log_power.shape
        G = K // 3
        # Group masks into (fundamental, 2nd, 3rd) triples
        lp = log_power[:, :, : G * 3].view(B, C, G, 3)  # (B, C, G, 3)
        fund = lp[:, :, :, 0]  # (B, C, G)
        h2 = lp[:, :, :, 1]  # (B, C, G)
        h3 = lp[:, :, :, 2]  # (B, C, G)
        # Log-ratios
        r2 = h2 - fund  # (B, C, G)
        r3 = h3 - fund  # (B, C, G)
        return torch.cat([r2, r3], dim=-1)  # (B, C, 2G)

    def _compute_local_snr(self, log_power: torch.Tensor) -> torch.Tensor:
        """Local SNR: log(peak / neighbor).
        For each mask, compare to adjacent masks.
        """
        B, C, K = log_power.shape
        # Pad for boundary handling
        padded = F.pad(log_power, (1, 1), mode="replicate")  # (B, C, K+2)
        # Neighbor = (left + right) / 2
        left = padded[:, :, :K]  # (B, C, K)
        right = padded[:, :, 2:]  # (B, C, K)
        neighbor = (left + right) / 2
        snr = log_power - neighbor  # (B, C, K)
        return snr

    def forward(self, x: torch.Tensor) -> dict:
        """
        x: (B, C, T) raw EEG
        Returns: dict with logits, embedding, gates
        """
        B, C, T = x.shape

        spec = torch.fft.rfft(x, dim=-1)  # (B, C, F)

        masks = self.masks()  # (K, F)

        log_power = self._compute_log_power(spec, masks)  # (B, C, K)
        harmonic = (
            self._compute_harmonic_ratios(log_power) if self.use_harmonic else None
        )
        snr = self._compute_local_snr(log_power) if self.use_snr else None

        lp_pooled = log_power.mean(dim=1) if self.use_freq_gate else None
        f_w = (
            self.freq_gate(lp_pooled)
            if self.use_freq_gate
            else torch.ones(B, log_power.shape[-1], device=x.device)
        )
        ch_in = log_power.mean(dim=-1) if self.use_ch_gate else None
        ch_w = (
            self.ch_gate(ch_in)
            if self.use_ch_gate
            else torch.ones(B, C, device=x.device)
        )
        s_w = torch.ones(B, 3, device=x.device)  # default if no stat gate

        if self.use_stat_gate:
            h_mean = (
                harmonic.mean(dim=(1, 2))
                if harmonic is not None
                else torch.zeros(B, device=x.device)
            )
            s_mean = (
                snr.mean(dim=(1, 2))
                if snr is not None
                else torch.zeros(B, device=x.device)
            )
            stat_in = torch.stack([log_power.mean(dim=(1, 2)), h_mean, s_mean], dim=-1)
            s_w = self.stat_gate(stat_in)

        lp_gated = log_power
        if self.use_freq_gate:
            lp_gated = lp_gated * f_w.unsqueeze(1)
        if self.use_ch_gate:
            lp_gated = lp_gated * ch_w.unsqueeze(-1)

        # Build feature list
        feat_list = [lp_gated.reshape(B, -1)]

        if harmonic is not None and harmonic.shape[-1] > 0:
            # harmonic is (B, C, 2G), use simple mean projection to K-dim for gating
            harm_aligned = F.interpolate(
                harmonic.transpose(1, 2), size=log_power.shape[-1], mode="linear"
            ).transpose(1, 2)
            harm_gated = harm_aligned
            if self.use_ch_gate:
                harm_gated = harm_gated * ch_w.unsqueeze(-1)
            feat_list.append(harm_gated.reshape(B, -1))

        if snr is not None:
            snr_gated = snr  # (B, C, K) — same dims as log_power
            if self.use_freq_gate:
                snr_gated = snr_gated * f_w.unsqueeze(1)
            if self.use_ch_gate:
                snr_gated = snr_gated * ch_w.unsqueeze(-1)
            feat_list.append(snr_gated.reshape(B, -1))

        feats = torch.cat(feat_list, dim=-1)

        z = self.embedding(feats)  # (B, E)

        logits = self.classifier(z)

        # Regularization: separation loss
        sep_loss = self.masks.get_separation_loss()

        return {
            "logits": logits,
            "embedding": z,
            "freq_gate": f_w,
            "ch_gate": ch_w,
            "stat_gate": s_w,
            "sep_loss": sep_loss,
        }
