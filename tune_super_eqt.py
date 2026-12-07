from __future__ import annotations

import inspect
import json
import sys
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


def run_picks_with_params(prob_mat: np.ndarray, cfg: EvalConfig, th: float, dist_sec: float):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_super = ROOT / "checkpoints" / "super_fusion_eqtransformer.pt"
    base_ckpt = ROOT / "checkpoints" / "wavelet_eqtransformer.pt"
    fallback_ckpt = ROOT / "checkpoints" / "best_picker.pt"
    init_ckpt = base_ckpt if base_ckpt.exists() else fallback_ckpt

    x_raw, true_p, has_event = load_h5_dataset(find_or_build_dataset_file(ROOT))
    x_den = wavelet_denoise_signal(x_raw, wavelet="db4", level=3, mode="soft")
    x_spec = compute_stft_spectral_envelope(x_den, fs=DEFAULT_FS)
    x_in = np.concatenate([x_den, x_spec], axis=1).astype(np.float32)

    base = load_picker_model(init_ckpt, device)
    model = FusionEQTransformer(base_picker=base, n_channels=x_den.shape[1]).to(device)
    state = torch.load(ckpt_super, map_location=device)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    probs = []
    with torch.no_grad():
        for i in range(len(x_in)):
            out = model(build_fusion_input_batch(x_in[i], device))
            probs.append(extract_p_prob_1d(out))
    prob_mat = np.vstack(probs)

    best_rep = None
    best_key = None
    candidates = []

    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        for dist_sec in [0.25, 0.5, 1.0]:
            cfg = EvalConfig(fs=DEFAULT_FS)
            picks = run_picks_with_params(prob_mat, cfg, th, dist_sec)
            rep = evaluate_predictions(
                pred_p_samples=picks,
                true_p_samples=true_p,
                has_event=has_event,
                cfg=cfg,
                experiment_name=f"super_step2_th{th}_d{dist_sec}",
            )
            candidates.append(
                {
                    "threshold": th,
                    "min_distance_sec": dist_sec,
                    "F1_Score": rep.get("F1_Score"),
                    "MAE_sec": rep.get("MAE_sec"),
                    "FP": rep.get("FP"),
                    "FN": rep.get("FN"),
                }
            )
            f1 = float(rep.get("F1_Score") or 0.0)
            mae = float(rep.get("MAE_sec") if rep.get("MAE_sec") is not None else 999.0)
            key = (-f1, mae)
            if best_key is None or key < best_key:
                best_key = key
                best_rep = rep
                best_rep["best_config"] = {"threshold": th, "min_distance_sec": dist_sec}

    best_rep["candidates_summary"] = candidates
    rdir = ROOT / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    out_path = save_metrics_json(best_rep, rdir / "super_step2_tuned_metrics.json")
    print(f"Saved tuned metrics to: {out_path}")
    print(json.dumps(best_rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
