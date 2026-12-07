from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _fusion_net import FusionEQTransformer, build_fusion_input_batch
from _stft_mod import compute_stft_spectral_envelope
from evaluation.benchmark_eval import (
    DEFAULT_FS,
    EvalConfig,
    evaluate_predictions,
    extract_p_picks_from_probs,
    save_metrics_json,
)
from evaluation.run_baseline import (
    extract_p_prob_1d,
    find_or_build_dataset_file,
    load_h5_dataset,
    load_picker_model,
)
from train_wavelet_eqt import wavelet_denoise_signal


def extract_picks(prob_mat: np.ndarray, cfg: EvalConfig, th: float = 0.5, dist_sec: float = 0.5):
    if hasattr(cfg, "threshold"):
        setattr(cfg, "threshold", th)
    if hasattr(cfg, "min_distance_sec"):
        setattr(cfg, "min_distance_sec", dist_sec)
    sig = inspect.signature(extract_p_picks_from_probs)
    kwargs = {}
    if "threshold" in sig.parameters:
        kwargs["threshold"] = th
    if "min_distance_sec" in sig.parameters:
        kwargs["min_distance_sec"] = dist_sec
    elif "min_distance_samples" in sig.parameters:
        kwargs["min_distance_samples"] = max(1, int(round(dist_sec * DEFAULT_FS)))
    picks, _ = extract_p_picks_from_probs(prob_mat, cfg, **kwargs)
    return picks


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_super = ROOT / "checkpoints" / "super_fusion_eqtransformer.pt"
    base_ckpt = ROOT / "checkpoints" / "wavelet_eqtransformer.pt"
    fallback_ckpt = ROOT / "checkpoints" / "best_picker.pt"
    init_ckpt = base_ckpt if base_ckpt.exists() else fallback_ckpt

    print("[1/2] Loading dataset & model...", flush=True)
    x_raw, true_p, has_event = load_h5_dataset(find_or_build_dataset_file(ROOT))

    base = load_picker_model(init_ckpt, device)
    model = FusionEQTransformer(base_picker=base, n_channels=x_raw.shape[1]).to(device)
    state = torch.load(ckpt_super, map_location=device)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    rng = np.random.default_rng(42)
    noise_levels = [0.0, 0.05, 0.10, 0.20]
    report = {"experiment": "super_step3_noise_robustness", "levels": []}

    print("[2/2] Running noise levels...", flush=True)
    for sigma in noise_levels:
        if sigma > 0:
            std_per_sample = np.std(x_raw, axis=-1, keepdims=True)
            x_noisy = (x_raw + rng.normal(0.0, sigma, size=x_raw.shape) * std_per_sample).astype(np.float32)
        else:
            x_noisy = x_raw.astype(np.float32)

        x_den = wavelet_denoise_signal(x_noisy, wavelet="db4", level=3, mode="soft")
        x_spec = compute_stft_spectral_envelope(x_den, fs=DEFAULT_FS)
        x_in = np.concatenate([x_den, x_spec], axis=1).astype(np.float32)

        probs = []
        with torch.no_grad():
            for i in range(len(x_in)):
                out = model(build_fusion_input_batch(x_in[i], device))
                probs.append(extract_p_prob_1d(out))

        cfg = EvalConfig(fs=DEFAULT_FS)
        picks = extract_picks(np.vstack(probs), cfg, th=0.5, dist_sec=0.5)
        ev = evaluate_predictions(
            pred_p_samples=picks,
            true_p_samples=true_p,
            has_event=has_event,
            cfg=cfg,
            experiment_name=f"noise_sigma_{sigma}",
        )
        row = {
            "noise_sigma": sigma,
            "F1_Score": ev.get("F1_Score"),
            "MAE_sec": ev.get("MAE_sec"),
            "TP": ev.get("TP"),
            "FP": ev.get("FP"),
            "FN": ev.get("FN"),
        }
        report["levels"].append(row)
        print(
            f"sigma={sigma:.2f} | F1={row['F1_Score']} | MAE={row['MAE_sec']} | FP={row['FP']} | FN={row['FN']} | {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    rdir = ROOT / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    out_path = save_metrics_json(report, rdir / "super_step3_noise_robustness.json")
    print(f"Saved noise robustness report to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
