from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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
from train_wavelet_eqt import (
    build_p_target_mask,
    forward_p_prob_tensor,
    wavelet_denoise_signal,
)


def train_super_stage1(x_raw, true_p, has_event, ckpt_path, device, epochs=6, batch_size=8):
    t0 = time.perf_counter()
    print("[1/4] Computing Wavelet (db4 L3) & STFT (1-25 Hz)...", flush=True)
    x_den = wavelet_denoise_signal(x_raw, wavelet="db4", level=3, mode="soft")
    x_spec = compute_stft_spectral_envelope(x_den, fs=DEFAULT_FS)

    print(f"[2/4] Loading base picker from: {ckpt_path}", flush=True)
    base = load_picker_model(ckpt_path, device)
    model = FusionEQTransformer(base_picker=base, n_channels=x_den.shape[1]).to(device)

    x_in = np.concatenate([x_den, x_spec], axis=1).astype(np.float32)
    seq_len = x_in.shape[-1]
    y_targets = np.stack(
        [build_p_target_mask(seq_len, int(true_p[i]), int(has_event[i])) for i in range(len(x_in))],
        axis=0,
    ).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_in), torch.from_numpy(y_targets)),
        batch_size=min(batch_size, max(1, len(x_in))),
        shuffle=True,
    )

    base_params = list(model.base_picker.parameters())
    fusion_params = [p for n, p in model.named_parameters() if not n.startswith("base_picker.")]

    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1e-4},
            {"params": fusion_params, "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
    crit = nn.BCELoss()

    print(f"[3/4] Starting differential fine-tuning for {epochs} epochs on {device}...", flush=True)
    model.train()
    for ep in range(1, epochs + 1):
        el, nb = 0.0, 0
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            opt.zero_grad()
            loss = crit(forward_p_prob_tensor(model(bx), seq_len), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            el += float(loss.item())
            nb += 1
        sched.step()
        print(f"Epoch {ep}/{epochs} - loss: {el / max(1, nb):.5f} - elapsed: {time.perf_counter() - t0:.1f}s", flush=True)

    print("[4/4] Evaluating Super Stage 1...", flush=True)
    model.eval()
    cfg = EvalConfig(fs=DEFAULT_FS)
    probs, times = [], []
    with torch.no_grad():
        _ = model(build_fusion_input_batch(x_in[0], device))
        for i in range(len(x_in)):
            inp = build_fusion_input_batch(x_in[i], device)
            ts = time.perf_counter()
            out = model(inp)
            times.append((time.perf_counter() - ts) * 1000.0)
            probs.append(extract_p_prob_1d(out))

    picks, _ = extract_p_picks_from_probs(np.vstack(probs), cfg)
    rep = evaluate_predictions(
        pred_p_samples=picks,
        true_p_samples=true_p,
        has_event=has_event,
        cfg=cfg,
        inference_times_ms=times,
        experiment_name="super_step1_joint_finetune",
    )
    rep["super_stage"] = {
        "stage": "joint_base_and_fusion_finetune",
        "epochs": epochs,
        "base_lr": 1e-4,
        "fusion_lr": 5e-4,
        "alpha_learned": round(float(torch.sigmoid(model.fusion_alpha).detach().cpu().item()), 6),
    }
    rep["device"] = str(device)
    return model, rep


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ckpt = ROOT / "checkpoints" / "wavelet_eqtransformer.pt"
    fallback_ckpt = ROOT / "checkpoints" / "best_picker.pt"
    ckpt_path = base_ckpt if base_ckpt.exists() else fallback_ckpt

    print("Loading dataset...", flush=True)
    x_raw, true_p, has_event = load_h5_dataset(find_or_build_dataset_file(ROOT))

    model, report = train_super_stage1(
        x_raw=x_raw,
        true_p=true_p,
        has_event=has_event,
        ckpt_path=ckpt_path,
        device=device,
        epochs=6,
        batch_size=8,
    )

    ckpt_out = ROOT / "checkpoints" / "super_fusion_eqtransformer.pt"
    torch.save({"model_state_dict": model.state_dict(), "metrics": report}, ckpt_out)

    rdir = ROOT / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    mfile = save_metrics_json(report, rdir / "super_step1_metrics.json")
    print(f"Saved Super checkpoint to: {ckpt_out}")
    print(f"Saved Super Step 1 metrics to: {mfile}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
