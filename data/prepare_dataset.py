from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np

DEFAULT_FS: float = 100.0
DEFAULT_SIGNAL_LEN: int = 6000
EPS: float = 1e-8


@dataclass(frozen=True)
class DatasetConfig:
    """إعدادات تجهيز بيانات الزلازل، الضوضاء، والأهداف الاحتمالية."""

    fs: float = DEFAULT_FS
    signal_len: int = DEFAULT_SIGNAL_LEN
    sigma_samples: float = 20.0
    pre_p_window: int = 400      # نافذة ما قبل وصول P لتقدير الضوضاء المحلية (4 ثوانٍ عند 100Hz)
    post_p_window: int = 400     # نافذة ما بعد وصول P لتقدير طاقة الإشارة الزلزالية
    base_seed: int = 42


def ensure_trace_shape(trace: np.ndarray, expected_len: int = DEFAULT_SIGNAL_LEN, expected_ch: int = 3) -> np.ndarray:
    """توحيد شكل الإشارة إلى (L, C) وتنظيف القيم غير الصالحة."""
    arr = np.asarray(trace, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D trace array, got shape {arr.shape}")

    if arr.shape == (expected_ch, expected_len):
        arr = np.swapaxes(arr, 0, 1)

    if arr.shape != (expected_len, expected_ch):
        raise ValueError(f"Invalid trace shape {arr.shape}; expected ({expected_len}, {expected_ch})")

    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def estimate_signal_snr_db(
    signal: np.ndarray,
    noise: np.ndarray,
    p_arrival_idx: Optional[int] = None,
    cfg: DatasetConfig = DatasetConfig(),
) -> float:
    """
    حساب SNR بالديسيبل:
    إذا توفر مؤشر وصول P صالح، يُحسب كنسبة طاقة الإشارة في نافذة بعد P إلى الضوضاء قبل P.
    وإلا يُحسب كنسبة متوسط الطاقة الكلية للإشارة إلى متوسط طاقة الضوضاء.
    """
    sig = ensure_trace_shape(signal, cfg.signal_len, 3)
    ns = ensure_trace_shape(noise, cfg.signal_len, 3)

    if p_arrival_idx is not None and 0 <= int(p_arrival_idx) < cfg.signal_len:
        idx = int(p_arrival_idx)
        n_start = max(0, idx - cfg.pre_p_window)
        n_end = idx
        s_start = idx
        s_end = min(cfg.signal_len, idx + cfg.post_p_window)

        if n_end > n_start and s_end > s_start:
            noise_power = float(np.mean(sig[n_start:n_end] ** 2)) + EPS
            sig_power = float(np.mean(sig[s_start:s_end] ** 2)) + EPS
            return 10.0 * np.log10(sig_power / noise_power)

    sig_power = float(np.mean(sig ** 2)) + EPS
    noise_power = float(np.mean(ns ** 2)) + EPS
    return 10.0 * np.log10(sig_power / noise_power)


def mix_at_snr(
    signal: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    cfg: DatasetConfig = DatasetConfig(),
    per_channel: bool = True,
) -> np.ndarray:
    """
    دمج إشارة زلزال مع إشارة ضوضاء عند نسبة SNR مستهدفة بالديسيبل.
    per_channel=True يضبط مستوى الضوضاء لكل محور (Z, N, E) بدقة.
    """
    sig = ensure_trace_shape(signal, cfg.signal_len, 3)
    ns = ensure_trace_shape(noise, cfg.signal_len, 3)

    snr_linear = 10.0 ** (float(snr_db) / 10.0)

    if per_channel:
        sig_p = np.mean(sig ** 2, axis=0, keepdims=True) + EPS
        ns_p = np.mean(ns ** 2, axis=0, keepdims=True) + EPS
        scale = np.sqrt((sig_p / snr_linear) / ns_p)
    else:
        sig_p = float(np.mean(sig ** 2)) + EPS
        ns_p = float(np.mean(ns ** 2)) + EPS
        scale = np.sqrt((sig_p / snr_linear) / ns_p)

    mixed = sig + scale * ns
    return np.nan_to_num(mixed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_gaussian_target(
    length: int = DEFAULT_SIGNAL_LEN,
    arrival_idx: Optional[int] = None,
    sigma_samples: float = 20.0,
) -> np.ndarray:
    """توليد هدف احتمالي جاوسي (0..1) متمركز حول عينة الوصول المحددة."""
    if length <= 0:
        raise ValueError("length must be positive")
    if sigma_samples <= 0:
        raise ValueError("sigma_samples must be positive")

    if arrival_idx is None or np.isnan(arrival_idx):
        return np.zeros(length, dtype=np.float32)

    idx = float(arrival_idx)
    if idx < 0.0 or idx >= float(length):
        return np.zeros(length, dtype=np.float32)

    t = np.arange(length, dtype=np.float32)
    target = np.exp(-0.5 * ((t - idx) / float(sigma_samples)) ** 2)
    return np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def zscore_normalize(trace: np.ndarray, expected_len: int = DEFAULT_SIGNAL_LEN) -> np.ndarray:
    """تطبيع Z-score لكل قناة (محور) بشكل مستقل مع حماية من القسمة على صفر."""
    arr = ensure_trace_shape(trace, expected_len, 3)
    mean = np.mean(arr, axis=0, keepdims=True)
    std = np.std(arr, axis=0, keepdims=True)
    norm = np.where(std > EPS, (arr - mean) / (std + EPS), 0.0)
    return np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_mixed_batch(
    eq_h5_path: str | Path,
    noise_h5_path: str | Path,
    indices: np.ndarray,
    snr_db: Optional[float] = 0.0,
    noise_only_ratio: float = 0.0,
    cfg: DatasetConfig = DatasetConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    بناء دفعة منضبطة وقابلة للتكرار:
    - إذا كان snr_db محدداً: يخلط الزلزال مع الضوضاء عند هذا المستوى.
    - إذا كان snr_db=None: يستخدم الإشارة الأصلية كما هي.
    - noise_only_ratio: نسبة العينات التي تُستبدل بضوضاء فقط (بدون زلزال) لاختبار الإنذارات الخاطئة.
    يُرجع: (X, Y_p_target, p_arrivals_clean, has_event)
    """
    eq_path = Path(eq_h5_path)
    ns_path = Path(noise_h5_path)
    if not eq_path.exists():
        raise FileNotFoundError(f"EQ HDF5 file not found: {eq_path}")
    if not ns_path.exists():
        raise FileNotFoundError(f"Noise HDF5 file not found: {ns_path}")

    idx_arr = np.asarray(indices, dtype=np.int64)
    n_total = len(idx_arr)
    if n_total == 0:
        raise ValueError("indices must not be empty")

    rng = np.random.default_rng(cfg.base_seed)
    n_noise_only = int(round(n_total * float(noise_only_ratio)))
    noise_only_mask = np.zeros(n_total, dtype=bool)
    if n_noise_only > 0:
        chosen = rng.choice(n_total, size=min(n_noise_only, n_total), replace=False)
        noise_only_mask[chosen] = True

    x_out = np.zeros((n_total, cfg.signal_len, 3), dtype=np.float32)
    y_out = np.zeros((n_total, cfg.signal_len), dtype=np.float32)
    p_out = np.full(n_total, -1.0, dtype=np.float32)
    has_event = np.ones(n_total, dtype=bool)

    with h5py.File(eq_path, "r") as f_eq, h5py.File(ns_path, "r") as f_ns:
        eq_ds = f_eq["traces"]
        p_ds = f_eq["p_arrival"]
        ns_ds = f_ns["traces"]
        ns_len = ns_ds.shape[0]

        for i, sample_idx in enumerate(idx_arr):
            ns_idx = int(rng.integers(0, ns_len))
            ns_trace = ensure_trace_shape(ns_ds[ns_idx], cfg.signal_len, 3)

            if noise_only_mask[i]:
                x_out[i] = zscore_normalize(ns_trace, cfg.signal_len)
                y_out[i] = np.zeros(cfg.signal_len, dtype=np.float32)
                p_out[i] = -1.0
                has_event[i] = False
            else:
                eq_trace = ensure_trace_shape(eq_ds[int(sample_idx)], cfg.signal_len, 3)
                p_val = float(p_ds[int(sample_idx)])

                if snr_db is not None:
                    mixed = mix_at_snr(eq_trace, ns_trace, snr_db=float(snr_db), cfg=cfg, per_channel=True)
                else:
                    mixed = eq_trace

                x_out[i] = zscore_normalize(mixed, cfg.signal_len)
                y_out[i] = make_gaussian_target(cfg.signal_len, p_val, sigma_samples=cfg.sigma_samples)
                p_out[i] = p_val
                has_event[i] = True

    return x_out, y_out, p_out, has_event


if __name__ == "__main__":
    cfg = DatasetConfig()
    rng = np.random.default_rng(cfg.base_seed)
    fake_eq = rng.normal(0.0, 20.0, size=(cfg.signal_len, 3)).astype(np.float32)
    fake_eq[1000:1300, :] += rng.normal(0.0, 250.0, size=(300, 3)).astype(np.float32)
    fake_ns = rng.normal(0.0, 30.0, size=(cfg.signal_len, 3)).astype(np.float32)

    snr_est = estimate_signal_snr_db(fake_eq, fake_ns, p_arrival_idx=1000, cfg=cfg)
    mixed_0db = mix_at_snr(fake_eq, fake_ns, snr_db=0.0, cfg=cfg, per_channel=True)
    norm_0db = zscore_normalize(mixed_0db, cfg.signal_len)
    target_p = make_gaussian_target(cfg.signal_len, arrival_idx=1000, sigma_samples=cfg.sigma_samples)

    print(f"Estimated SNR (dB): {snr_est:.2f}")
    print(f"X shape: {norm_0db.shape}, dtype: {norm_0db.dtype}, mean: {norm_0db.mean():.4f}, std: {norm_0db.std():.4f}")
    print(f"Y shape: {target_p.shape}, dtype: {target_p.dtype}, peak idx: {int(np.argmax(target_p))}")
