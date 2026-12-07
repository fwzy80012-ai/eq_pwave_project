from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark_eval import (
    DEFAULT_FS,
    EvalConfig,
    evaluate_predictions,
    save_metrics_json,
)
from evaluation.run_baseline import (
    extract_p_prob_1d,
    find_or_build_dataset_file,
    load_h5_dataset,
    load_picker_model,
    prepare_tensor,
)
from train_wavelet_eqt import match_model_input_channels, wavelet_denoise_signal


def extract_picks_and_confidence(
    p_probs: np.ndarray,
    cfg: EvalConfig = EvalConfig(),
    window_radius: int = 25,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    استخراج موقع موجة P وحساب Confidence Score لكل عينة في [0.0, 1.0]:
    - peak_prob: أقصى احتمال عند القمة المختارة (0 إذا لم توجد قمة تتجاوز العتبة)
    - sharpness: نسبة تركيز الاحتمال حول القمة مقارنة بنافذة مجاورة
    - margin: الفرق النسبي فوق عتبة الاحتمال prob_threshold
    """
    probs = np.asarray(p_probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probability array (N, L), got shape {probs.shape}")

    n_samples, seq_len = probs.shape
    pred_samples = np.full((n_samples,), cfg.no_pick_value, dtype=np.int64)
    confidence_scores = np.zeros((n_samples,), dtype=np.float64)
    per_sample_details: List[Dict[str, Any]] = []

    denom_margin = max(1e-6, 1.0 - float(cfg.prob_threshold))

    for i in range(n_samples):
        row = np.nan_to_num(probs[i], nan=0.0, posinf=1.0, neginf=0.0)
        peaks, _ = find_peaks(
            row,
            height=cfg.prob_threshold,
            distance=max(1, int(cfg.min_distance_samples)),
        )

        if len(peaks) == 0:
            max_bg = float(np.max(row)) if row.size > 0 else 0.0
            no_pick_conf = float(np.clip(1.0 - max_bg / max(1e-6, float(cfg.prob_threshold)), 0.0, 1.0))
            confidence_scores[i] = no_pick_conf
            per_sample_details.append(
                {
                    "index": i,
                    "has_pick": False,
                    "pred_p_sample": int(cfg.no_pick_value),
                    "confidence_score": round(no_pick_conf, 6),
                    "peak_prob": 0.0,
                    "sharpness": 0.0,
                    "margin_score": 0.0,
                }
            )
            continue

        best_idx = int(peaks[int(np.argmax(row[peaks]))])
        peak_prob = float(np.clip(row[best_idx], 0.0, 1.0))

        left = max(0, best_idx - window_radius)
        right = min(seq_len, best_idx + window_radius + 1)
        win = row[left:right]
        mean_local = float(np.mean(win)) if win.size > 0 else 0.0
        sharpness = float(np.clip((peak_prob - mean_local) / max(1e-6, peak_prob), 0.0, 1.0))
        margin_score = float(np.clip((peak_prob - float(cfg.prob_threshold)) / denom_margin, 0.0, 1.0))

        conf = float(np.clip(0.55 * peak_prob + 0.25 * sharpness + 0.20 * margin_score, 0.0, 1.0))

        pred_samples[i] = best_idx
        confidence_scores[i] = conf
        per_sample_details.append(
            {
                "index": i,
                "has_pick": True,
                "pred_p_sample": best_idx,
                "pred_p_sec": round(best_idx / float(cfg.fs), 6),
                "confidence_score": round(conf, 6),
                "peak_prob": round(peak_prob, 6),
                "sharpness": round(sharpness, 6),
                "margin_score": round(margin_score, 6),
            }
        )

    return pred_samples, confidence_scores, per_sample_details


def find_step2_checkpoint(root: Path) -> Path:
    step2_ckpt = root / "checkpoints" / "wavelet_eqtransformer.pt"
    if step2_ckpt.exists() and step2_ckpt.is_file():
        return step2_ckpt
    fallback = root / "checkpoints" / "best_picker.pt"
    if fallback.exists():
        return fallback
    raise FileNotFoundError("No checkpoint found in checkpoints directory.")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = find_step2_checkpoint(ROOT)
    h5_path = find_or_build_dataset_file(ROOT)

    x_raw, true_p, has_event = load_h5_dataset(h5_path)
    x_den = wavelet_denoise_signal(x_raw, wavelet="db4", level=3, mode="soft")

    model = load_picker_model(ckpt_path, device)
    expected_in = getattr(model, "in_channels", x_den.shape[1])
    x_in = match_model_input_channels(x_den, expected_in)

    cfg = EvalConfig(fs=DEFAULT_FS)

    with torch.no_grad():
        _ = model(prepare_tensor(x_in[0], model, device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    probs_list, infer_times_ms = [], []
    with torch.no_grad():
        for i in range(len(x_in)):
            inp = prepare_tensor(x_in[i], model, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(extract_p_prob_1d(out))

    probs_2d = np.vstack(probs_list)
    pred_picks, conf_scores, details = extract_picks_and_confidence(probs_2d, cfg)

    report = evaluate_predictions(
        pred_p_samples=pred_picks,
        true_p_samples=true_p,
        has_event=has_event,
        cfg=cfg,
        inference_times_ms=infer_times_ms,
        experiment_name="step3_wavelet_eqt_confidence",
    )
    report["checkpoint"] = str(ckpt_path.relative_to(ROOT))
    report["device"] = str(device)
    report["confidence_summary"] = {
        "mean": round(float(np.mean(conf_scores)), 6),
        "min": round(float(np.min(conf_scores)), 6),
        "max": round(float(np.max(conf_scores)), 6),
        "median": round(float(np.median(conf_scores)), 6),
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = save_metrics_json(report, results_dir / "step3_confidence_metrics.json")
    preds_file = results_dir / "step3_predictions_confidence.json"
    preds_file.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved Step 3 metrics to: {metrics_file}")
    print(f"Saved per-sample confidence to: {preds_file}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
