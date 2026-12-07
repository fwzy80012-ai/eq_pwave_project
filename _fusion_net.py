from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ChannelSE1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D seismic feature maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class FusionEQTransformer(nn.Module):
    """Strong gated multi-scale fusion of Wavelet waveforms and STFT envelopes."""

    def __init__(self, base_picker: nn.Module, n_channels: int) -> None:
        super().__init__()
        self.base_picker = base_picker
        self.base_in_channels = int(getattr(base_picker, "in_channels", 3))
        self.in_channels = n_channels * 2

        self.local_branch = nn.Conv1d(n_channels * 2, n_channels, kernel_size=5, padding=2)
        self.context_branch = nn.Conv1d(n_channels * 2, n_channels, kernel_size=15, padding=7, groups=max(1, n_channels))
        self.gate_head = nn.Sequential(
            nn.Conv1d(n_channels * 2, n_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(n_channels, n_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.se_attn = ChannelSE1d(n_channels)
        self.fusion_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.channel_align = nn.Conv1d(n_channels, self.base_in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, C, L), got {tuple(x.shape)}")
        c = x.shape[1] // 2
        if c >= 1 and x.shape[1] == 2 * c:
            x_wave = x[:, :c, :]
            x_spec = x[:, c:, :]
            mixed = 0.5 * (self.local_branch(x) + self.context_branch(x))
            gate = self.gate_head(x)
            fused_delta = self.se_attn(gate * mixed * (1.0 + x_spec))
            fused_wave = x_wave + torch.sigmoid(self.fusion_alpha) * fused_delta
            aligned = self.channel_align(fused_wave)
        else:
            aligned = x

        if aligned.shape[1] != self.base_in_channels:
            if aligned.shape[1] > self.base_in_channels:
                aligned = aligned[:, : self.base_in_channels, :]
            else:
                aligned = nn.functional.pad(
                    aligned, (0, 0, 0, self.base_in_channels - aligned.shape[1])
                )

        return self.base_picker(aligned)


def build_fusion_input_batch(sample_2c: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(sample_2c, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    return torch.from_numpy(arr).to(device)
