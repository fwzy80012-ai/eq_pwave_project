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

def train_and_evaluate_fusion(x_raw, true_p, has_event, ckpt_path, device, epochs=8, batch_size=8, lr=3e-4):
    t0 = time.perf_counter()
    x_den = wavelet_denoise_signal(x_raw, wavelet="db4", level=3, mode="soft")
    x_spec = compute_stft_spectral_envelope(x_den, fs=DEFAULT_FS)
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

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.BCELoss()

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
        print(f"Epoch {ep}/{epochs} - loss: {el / max(1, nb):.5f} - elapsed: {time.perf_counter() - t0:.1f}s", flush=True)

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
        experiment_name="step4_fusion_wavelet_stft_eqt",
    )
    rep["fusion"] = {
        "streams": ["wavelet_db4_l3", "stft_envelope_1_25hz"],
        "gate": "conv1d_gated_residual_aligned",
        "alpha_learned": round(float(torch.sigmoid(model.fusion_alpha).detach().cpu().item()), 6),
    }
    rep["training"] = {"epochs": epochs, "batch_size": batch_size, "lr": lr}
    rep["device"] = str(device)
    return model, rep


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    step2_ckpt = ROOT / "checkpoints" / "wavelet_eqtransformer.pt"
    ckpt_path = step2_ckpt if step2_ckpt.exists() else (ROOT / "checkpoints" / "best_picker.pt")
    h5_path = find_or_build_dataset_file(ROOT)
    x_raw, true_p, has_event = load_h5_dataset(h5_path)

    model, report = train_and_evaluate_fusion(
        x_raw=x_raw,
        true_p=true_p,
        has_event=has_event,
        ckpt_path=ckpt_path,
        device=device,
        epochs=8,
        batch_size=8,
        lr=3e-4,
    )

    ckpt_out = ROOT / "checkpoints" / "fusion_eqtransformer.pt"
    torch.save({"model_state_dict": model.state_dict(), "metrics": report}, ckpt_out)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_metrics_json(report, results_dir / "step4_fusion_metrics.json")
    print(f"Saved Fusion+EQTransformer checkpoint to: {ckpt_out}")
    print(f"Saved Step 4 metrics to: {out_file}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
