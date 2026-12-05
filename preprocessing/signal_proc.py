from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

DEFAULT_FS: float = 100.0


@dataclass(frozen=True)
class SignalProcConfig:
    """إعدادات معالجة الإشارات الزلزالية ثلاثية القنوات."""

    fs: float = DEFAULT_FS
    lowcut_hz: float = 1.0
    highcut_hz: float = 20.0
    filter_order: int = 4
    remove_trend: bool = True
    normalize_per_channel: bool = True
    eps: float = 1e-8


def bandpass_filter_trace(
    trace: np.ndarray,
    cfg: SignalProcConfig = SignalProcConfig(),
) -> np.ndarray:
    """
    تطبيق فلتر تمرير نطاقي (Bandpass) على إشارة زلزالية.
    trace: مصفوفة شكلها (L,) أو (L, C).
    """
    arr = np.asarray(trace, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D (L,) or 2D (L, C) trace, got shape {arr.shape}")

    nyquist = 0.5 * float(cfg.fs)
    if not (0.0 < cfg.lowcut_hz < cfg.highcut_hz < nyquist):
        raise ValueError(
            f"Invalid cutoff frequencies ({cfg.lowcut_hz}, {cfg.highcut_hz}) for fs={cfg.fs}"
        )

    sos = butter(
        cfg.filter_order,
        [cfg.lowcut_hz, cfg.highcut_hz],
        btype="bandpass",
        fs=cfg.fs,
        output="sos",
    )

    if arr.ndim == 1:
        if arr.size <= 3 * cfg.filter_order:
            return arr.astype(np.float32)
        filtered = sosfiltfilt(sos, arr)
    else:
        if arr.shape[0] <= 3 * cfg.filter_order:
            return arr.astype(np.float32)
        filtered = sosfiltfilt(sos, arr, axis=0)

    return np.asarray(filtered, dtype=np.float32)


def preprocess_seismogram(
    trace: np.ndarray,
    cfg: SignalProcConfig = SignalProcConfig(),
) -> np.ndarray:
    """
    معالجة كاملة لإشارة زلزالية واحدة: detrend + bandpass + z-score normalization.
    trace: مصفوفة شكلها (L, C) حيث C عادة 3 قنوات.
    """
    arr = np.asarray(trace, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D seismogram (L, C), got shape {arr.shape}")

    out = arr.copy()
    if cfg.remove_trend and out.shape[0] > 1:
        out = detrend(out, axis=0, type="linear").astype(np.float32)

    out = bandpass_filter_trace(out, cfg=cfg)

    if cfg.normalize_per_channel:
        mean = np.mean(out, axis=0, keepdims=True)
        std = np.std(out, axis=0, keepdims=True)
        out = (out - mean) / np.maximum(std, cfg.eps)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_sliding_windows(
    trace: np.ndarray,
    window_size: int = 6000,
    step_size: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    تقسيم إشارة طويلة (L, C) إلى نوافذ زمنية مع إرجاع مؤشر بداية كل نافذة.
    """
    arr = np.asarray(trace, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (L, C), got shape {arr.shape}")
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive integers")

    n_len = arr.shape[0]
    if n_len <= window_size:
        padded = np.zeros((window_size, arr.shape[1]), dtype=np.float32)
        padded[:n_len] = arr
        return padded[None, ...], np.array([0], dtype=np.int64)

    starts = list(range(0, n_len - window_size + 1, step_size))
    if not starts or starts[-1] + window_size < n_len:
        starts.append(n_len - window_size)

    windows = np.stack([arr[s : s + window_size] for s in starts], axis=0)
    return windows.astype(np.float32), np.asarray(starts, dtype=np.int64)


if __name__ == "__main__":
    cfg = SignalProcConfig()
    rng = np.random.default_rng(123)

    t = np.arange(6000, dtype=np.float32) / cfg.fs
    raw = np.zeros((6000, 3), dtype=np.float32)
    for c in range(3):
        drift = 0.05 * t * (c + 1)
        low_freq_hum = 2.0 * np.sin(2.0 * np.pi * 0.2 * t)
        p_wave = 1.5 * np.exp(-((t - 10.0) ** 2) / (2 * 0.08 ** 2)) * np.sin(2.0 * np.pi * 8.0 * t)
        noise = 0.25 * rng.standard_normal(6000)
        raw[:, c] = drift + low_freq_hum + p_wave + noise

    clean = preprocess_seismogram(raw, cfg)
    wins, win_starts = extract_sliding_windows(clean, window_size=6000, step_size=3000)

    print("Clean shape:", clean.shape, "dtype:", clean.dtype)
    print("Mean per channel:", np.round(np.mean(clean, axis=0), 4))
    print("Std per channel:", np.round(np.std(clean, axis=0), 4))
    print("Windows shape:", wins.shape, "starts:", win_starts)
