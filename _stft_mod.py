from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_stft_spectral_envelope(
    x: np.ndarray,
    fs: float = 100.0,
    f_min: float = 1.0,
    f_max: float = 25.0,
    n_fft: int = 256,
    hop_length: int = 32,
) -> np.ndarray:
    """Compute normalized 1-25 Hz STFT energy envelope preserving (B, C, L) shape."""
    arr = np.asarray(x, dtype=np.float32)
    squeeze_back = False
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
        squeeze_back = True
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D input array, got shape {arr.shape}")

    _, _, seq_len = arr.shape
    t = torch.from_numpy(arr)
    win_len = min(n_fft, seq_len)
    hop = max(1, min(hop_length, win_len // 2 if win_len >= 2 else 1))
    window = torch.hann_window(win_len, dtype=torch.float32)

    # Reshape (B, C, L) -> (B*C, L) for batched STFT
    b, c, _ = t.shape
    flat = t.reshape(b * c, seq_len)
    spec = torch.stft(
        flat,
        n_fft=win_len,
        hop_length=hop,
        win_length=win_len,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.abs(spec) ** 2  # (B*C, F, T)
    freqs = torch.fft.rfftfreq(win_len, d=1.0 / float(fs))
    band_mask = (freqs >= float(f_min)) & (freqs <= float(f_max))
    if torch.any(band_mask):
        band_energy = mag[:, band_mask, :].mean(dim=1, keepdim=True)
    else:
        band_energy = mag.mean(dim=1, keepdim=True)

    env = F.interpolate(band_energy, size=seq_len, mode="linear", align_corners=False)
    env = env.reshape(b, c, seq_len)

    # Per-sample, per-channel z-score / min-max stabilization
    mean = env.mean(dim=-1, keepdim=True)
    std = env.std(dim=-1, keepdim=True).clamp_min(1e-6)
    env_norm = ((env - mean) / std).clamp(-5.0, 5.0)

    out = env_norm.numpy().astype(np.float32)
    return out[0] if squeeze_back else out
