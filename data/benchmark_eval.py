from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import find_peaks

DEFAULT_FS: float = 100.0


@dataclass(frozen=True)
class EvalConfig:
    """إعدادات تقييم التنبؤ بوصول الموجة الأولية P-Wave."""

    fs: float = DEFAULT_FS
    prob_threshold: float = 0.30
    min_distance_samples: int = 50
    tolerance_sec: float = 0.50
    no_pick_value: int = -1


def samples_to_seconds(samples: np.ndarray | float, fs: float = DEFAULT_FS) -> np.ndarray | float:
    """تحويل مؤشر العينات إلى ثوانٍ."""
    if isinstance(samples, (int, float)):
        return float(samples) / float(fs)
    return np.asarray(samples, dtype=np.float64) / float(fs)


def extract_p_picks_from_probs(
    p_probs: np.ndarray,
    cfg: EvalConfig = EvalConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    استخراج مؤشر العينة المتوقع لوصول P وأعلى قيمة احتمالية لكل إشارة.
    p_probs: مصفوفة شكلها (N, L) بقيم احتمالية بين 0 و 1.
    """
    probs = np.asarray(p_probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probability array (N, L), got shape {probs.shape}")

    n_samples = probs.shape[0]
    pred_samples = np.full(n_samples, cfg.no_pick_value, dtype=np.int64)
    peak_probs = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        row = np.nan_to_num(probs[i], nan=0.0, posinf=1.0, neginf=0.0)
        peaks, _ = find_peaks(row, height=cfg.prob_threshold, distance=cfg.min_distance_samples)
        if len(peaks) > 0:
            best_idx = peaks[int(np.argmax(row[peaks]))]
            pred_samples[i] = int(best_idx)
            peak_probs[i] = float(row[best_idx])
        else:
            peak_probs[i] = float(np.max(row)) if row.size > 0 else 0.0

    return pred_samples, peak_probs


def evaluate_predictions(
    pred_p_samples: Sequence[int] | np.ndarray,
    true_p_samples: Sequence[float] | np.ndarray,
    has_event: Sequence[bool] | np.ndarray,
    cfg: EvalConfig = EvalConfig(),
    inference_times_ms: Optional[Sequence[float] | np.ndarray] = None,
    experiment_name: str = "experiment",
) -> Dict[str, Optional[float | int | str]]:
    """حساب مؤشرات الأداء الكاملة والدقيقة لنظام كشف P-Wave."""
    preds = np.asarray(pred_p_samples, dtype=np.int64)
    trues = np.asarray(true_p_samples, dtype=np.float64)
    events = np.asarray(has_event, dtype=bool)

    if not (len(preds) == len(trues) == len(events)):
        raise ValueError("pred_p_samples, true_p_samples, and has_event must have identical length")

    tp = 0
    fp = 0
    fn = 0
    tn = 0
    abs_errors_sec: List[float] = []
    sq_errors_sec: List[float] = []

    for i in range(len(events)):
        pred_idx = int(preds[i])
        detected = pred_idx >= 0

        if events[i]:
            true_idx = float(trues[i])
            if detected and true_idx >= 0:
                err_sec = abs(
                    float(samples_to_seconds(pred_idx, cfg.fs))
                    - float(samples_to_seconds(true_idx, cfg.fs))
                )
                if err_sec <= cfg.tolerance_sec:
                    tp += 1
                    abs_errors_sec.append(err_sec)
                    sq_errors_sec.append(err_sec ** 2)
                else:
                    fn += 1
                    fp += 1
            else:
                fn += 1
        else:
            if detected:
                fp += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    n_noise_total = int(np.sum(~events))
    noise_detected = int(np.sum((~events) & (preds >= 0)))
    false_positive_rate = (noise_detected / n_noise_total) if n_noise_total > 0 else None

    mae_sec = float(np.mean(abs_errors_sec)) if abs_errors_sec else None
    rmse_sec = float(np.sqrt(np.mean(sq_errors_sec))) if sq_errors_sec else None
    median_ae_sec = float(np.median(abs_errors_sec)) if abs_errors_sec else None

    infer_arr = np.asarray(inference_times_ms, dtype=np.float64) if inference_times_ms is not None else None
    avg_infer_ms = float(np.mean(infer_arr)) if (infer_arr is not None and infer_arr.size > 0) else None
    p95_infer_ms = float(np.percentile(infer_arr, 95)) if (infer_arr is not None and infer_arr.size > 0) else None

    return {
        "experiment": experiment_name,
        "num_samples": int(len(events)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "False_Positive_Rate": round(false_positive_rate, 4) if false_positive_rate is not None else None,
        "MAE_sec": round(mae_sec, 4) if mae_sec is not None else None,
        "RMSE_sec": round(rmse_sec, 4) if rmse_sec is not None else None,
        "Median_AE_sec": round(median_ae_sec, 4) if median_ae_sec is not None else None,
        "Avg_Inference_ms": round(avg_infer_ms, 2) if avg_infer_ms is not None else None,
        "P95_Inference_ms": round(p95_infer_ms, 2) if p95_infer_ms is not None else None,
    }


def save_metrics_json(metrics: Dict[str, Optional[float | int | str]], out_path: str | Path) -> Path:
    """حفظ نتائج التقييم في ملف JSON منظم."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return path


if __name__ == "__main__":
    cfg = EvalConfig()
    rng = np.random.default_rng(42)

    probs = np.zeros((6, 6000), dtype=np.float64)
    true_p = np.array([1000.0, 1200.0, 900.0, 1500.0, 1100.0, -1.0])
    has_ev = np.array([True, True, True, True, True, False])

    for i in range(5):
        shift = int(rng.integers(-15, 16))
        t = np.arange(6000, dtype=np.float64)
        probs[i] = 0.92 * np.exp(-0.5 * ((t - (true_p[i] + shift)) / 20.0) ** 2)

    probs[5] = rng.uniform(0.0, 0.15, size=6000)

    pred_picks, _ = extract_p_picks_from_probs(probs, cfg)
    infer_times = rng.uniform(8.0, 15.0, size=6)
    report = evaluate_predictions(
        pred_picks,
        true_p,
        has_ev,
        cfg=cfg,
        inference_times_ms=infer_times,
        experiment_name="smoke_test",
    )

    print("Predicted picks:", pred_picks)
    print("Evaluation report:", json.dumps(report, indent=2, ensure_ascii=False))
    