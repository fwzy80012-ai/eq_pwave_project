from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class PWavePickerConfig:
    """إعدادات شبكة كشف موجة P الزلزالية (1D Conv U-style)."""

    in_channels: int = 3
    base_channels: int = 16
    dropout: float = 0.1


class ConvBlock1D(nn.Module):
    """بلوك التفاف أحادي البعد مع تطبيع ودالة تفعيل."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PWavePickerNet(nn.Module):
    """
    شبكة 1D لتقدير احتمالية وصول موجة P عند كل عينة زمنية.
    تقبل إدخالاً بشكل (B, L, C) أو (B, C, L) وتُرجع logits بشكل (B, L).
    """

    def __init__(self, cfg: PWavePickerConfig = PWavePickerConfig()) -> None:
        super().__init__()
        c1 = cfg.base_channels
        c2 = c1 * 2
        c3 = c1 * 4

        self.enc1 = ConvBlock1D(cfg.in_channels, c1, kernel_size=9, dropout=cfg.dropout)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.enc2 = ConvBlock1D(c1, c2, kernel_size=7, dropout=cfg.dropout)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock1D(c2, c3, kernel_size=5, dropout=cfg.dropout)

        self.up2 = nn.ConvTranspose1d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock1D(c2 * 2, c2, kernel_size=7, dropout=cfg.dropout)

        self.up1 = nn.ConvTranspose1d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock1D(c1 * 2, c1, kernel_size=9, dropout=cfg.dropout)

        self.head = nn.Conv1d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor, got shape {tuple(x.shape)}")

        # إذا كان الشكل (B, L, C) حيث C عادةً 3، حوّله إلى (B, C, L)
        if x.shape[-1] in (1, 3) and x.shape[1] > 8:
            x = x.transpose(1, 2)

        orig_len = x.shape[-1]
        # مواءمة الطول مع مضاعفات 4 للتقسيم والدمج النظيف
        pad_len = (4 - (orig_len % 4)) % 4
        if pad_len > 0:
            x = torch.nn.functional.pad(x, (0, pad_len))

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        if d2.shape[-1] != e2.shape[-1]:
            d2 = torch.nn.functional.pad(d2, (0, e2.shape[-1] - d2.shape[-1]))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-1] != e1.shape[-1]:
            d1 = torch.nn.functional.pad(d1, (0, e1.shape[-1] - d1.shape[-1]))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        logits = self.head(d1).squeeze(1)  # (B, L_padded)
        return logits[:, :orig_len]


def pick_pwave_sample(
    probs: np.ndarray,
    fs: float = 100.0,
    threshold: float = 0.5,
) -> Tuple[int, float, float]:
    """
    استخراج مؤشر العينة وزمن الوصول بالثواني وأعلى احتمالية من منحنى الاحتمالات (L,).
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"Expected non-empty 1D probability array, got shape {p.shape}")

    peak_idx = int(np.argmax(p))
    peak_prob = float(p[peak_idx])
    if peak_prob < threshold:
        return -1, -1.0, peak_prob

    return peak_idx, round(peak_idx / float(fs), 4), peak_prob


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PWavePickerNet(PWavePickerConfig()).to(device)
    model.eval()

    dummy_batch = torch.randn(2, 6000, 3, device=device)
    with torch.no_grad():
        logits = model(dummy_batch)
        probs = torch.sigmoid(logits).cpu().numpy()

    idx, t_sec, max_p = pick_pwave_sample(probs[0], fs=100.0, threshold=0.1)
    num_params = sum(p.numel() for p in model.parameters())
    print("Device:", device)
    print("Parameters:", num_params)
    print("Logits shape:", tuple(logits.shape))
    print("Sample 0 pick -> idx:", idx, "time_sec:", t_sec, "max_prob:", round(max_p, 4))
