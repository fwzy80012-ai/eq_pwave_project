from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import pywt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark_eval import (
    DEFAULT_FS,
    EvalConfig,
    evaluate_predictions,
    extract_p_picks_from_probs,
    save_metrics_json,
)
from evaluation.run_baseline import (
    extract_p_prob_1d,
    find_checkpoint_file,
    find_or_build_dataset_file,
    load_h5_dataset,
    load_picker_model,
    prepare_tensor,
)


def wavelet_denoise_signal(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "soft",
) -> np.ndarray:
    """تطبيق Wavelet Denoising على إشارات زلزالية بالشكل (N, C, L) أو (C, L) أو (L,)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    if arr.ndim == 1:
        arr_3d = arr[np.newaxis, np.newaxis, :]
    elif arr.ndim == 2:
        arr_3d = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        arr_3d = arr
    else:
        raise ValueError(f"Unsupported signal ndim for wavelet denoising: {arr.ndim}")

    out = np.empty_like(arr_3d, dtype=np.float32)
    n_samples, n_ch, sig_len = arr_3d.shape
    max_lvl = pywt.swt_max_level(sig_len) if sig_len > 0 else 1
    use_level = max(1, min(level, max_lvl)) if max_lvl >= 1 else 1

    for i in range(n_samples):
        for c in range(n_ch):
            sig = arr_3d[i, c]
            w_max = pywt.dwt_max_level(len(sig), pywt.Wavelet(wavelet).dec_len)
            lvl = max(1, min(use_level, w_max)) if w_max >= 1 else 1
            coeffs = pywt.wavedec(sig, wavelet=wavelet, level=lvl)
            detail = coeffs[-1]
            sigma = np.median(np.abs(detail)) / 0.6745 if detail.size > 0 else 0.0
            if sigma < 1e-8:
                sigma = float(np.std(detail)) if detail.size > 0 else 0.0
            uthresh = sigma * np.sqrt(2.0 * np.log(max(len(sig), 2)))
            denoised_coeffs = [coeffs[0]]
            for d in coeffs[1:]:
                denoised_coeffs.append(pywt.threshold(d, value=uthresh, mode=mode))
            rec = pywt.waverec(denoised_coeffs, wavelet=wavelet)[:sig_len]
            if len(rec) < sig_len:
                rec = np.pad(rec, (0, sig_len - len(rec)), mode="edge")
            out[i, c] = rec.astype(np.float32)

    return out.reshape(orig_shape)


def build_p_target_mask(seq_len: int, p_sample: int, has_ev: int, sigma: float = 25.0) -> np.ndarray:
    """بناء هدف احتمالي لموجة P بطول الإشارة L."""
    target = np.zeros((seq_len,), dtype=np.float32)
    if int(has_ev) == 1 and 0 <= int(p_sample) < seq_len:
        idx = np.arange(seq_len, dtype=np.float32)
        target = np.exp(-0.5 * ((idx - float(p_sample)) / sigma) ** 2).astype(np.float32)
    return target


def match_model_input_channels(x: np.ndarray, expected_in: int) -> np.ndarray:
    """مواءمة عدد القنوات C في (N, C, L) مع طبقة الدخل للنموذج."""
    if expected_in <= 0 or x.shape[1] == expected_in:
        return x
    if x.shape[1] > expected_in:
        return x[:, :expected_in, :]
    pad_c = expected_in - x.shape[1]
    return np.pad(x, ((0, 0), (0, pad_c), (0, 0)), mode="constant")


def forward_p_prob_tensor(raw_out, target_len: int) -> torch.Tensor:
    """استخراج Tensor لاحتمالات P بطول target_len مع الحفاظ على gradient للتدريب."""
    if isinstance(raw_out, (tuple, list)):
        out = raw_out[1] if len(raw_out) >= 3 else raw_out[0]
    elif isinstance(raw_out, dict):
        out = raw_out.get("p_prob", raw_out.get("prob_p", raw_out.get("p", next(iter(raw_out.values())))))
    else:
        out = raw_out

    if not isinstance(out, torch.Tensor):
        out = torch.as_tensor(out, dtype=torch.float32)

    out = out.squeeze()
    if out.ndim == 1:
        out = out.unsqueeze(0)
    elif out.ndim == 3:
        # (B, C, L) or (B, L, C) -> pick channel 0 if needed
        if out.shape[-1] == target_len:
            out = out[:, 0, :]
        elif out.shape[1] == target_len:
            out = out[:, :, 0]
        else:
            out = out.reshape(out.shape[0], -1)

    if out.shape[-1] != target_len:
        out = nn.functional.interpolate(
            out.unsqueeze(1), size=target_len, mode="linear", align_corners=False
        ).squeeze(1)

    return torch.sigmoid(out) if (out.min() < 0.0 or out.max() > 1.0) else torch.clamp(out, 1e-6, 1.0 - 1e-6)


def train_and_evaluate_wavelet_eqt(
    x_raw: np.ndarray,
    true_p: np.ndarray,
    has_event: np.ndarray,
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 3e-4,
) -> Tuple[nn.Module, dict]:
    x_den = wavelet_denoise_signal(x_raw, wavelet="db4", level=3, mode="soft")

    model = load_picker_model(ckpt_path, device)
    expected_in = getattr(model, "in_channels", x_den.shape[1])
    x_in = match_model_input_channels(x_den, expected_in)

    seq_len = x_in.shape[-1]
    y_targets = np.stack(
        [build_p_target_mask(seq_len, int(true_p[i]), int(has_event[i])) for i in range(len(x_in))],
        axis=0,
    ).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(x_in.astype(np.float32)),
        torch.from_numpy(y_targets),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, max(1, len(dataset))), shuffle=True)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCELoss()

    for _ in range(epochs):
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            raw_out = model(bx)
            pred_prob = forward_p_prob_tensor(raw_out, seq_len)
            loss = criterion(pred_prob, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

    model.eval()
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
    pred_picks, _ = extract_p_picks_from_probs(probs_2d, cfg)

    report = evaluate_predictions(
        pred_p_samples=pred_picks,
        true_p_samples=true_p,
        has_event=has_event,
        cfg=cfg,
        inference_times_ms=infer_times_ms,
        experiment_name="step2_wavelet_db4_eqtransformer",
    )
    report["denoising"] = {"method": "wavelet_dwt", "wavelet": "db4", "level": 3, "threshold_mode": "soft"}
    report["training"] = {"epochs": epochs, "batch_size": batch_size, "lr": lr}
    report["device"] = str(device)
    return model, report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = find_checkpoint_file(ROOT)
    h5_path = find_or_build_dataset_file(ROOT)
    x_data, true_p, has_event = load_h5_dataset(h5_path)

    model, report = train_and_evaluate_wavelet_eqt(
        x_raw=x_data,
        true_p=true_p,
        has_event=has_event,
        ckpt_path=ckpt_path,
        device=device,
        epochs=8,
        batch_size=8,
        lr=3e-4,
    )

    ckpt_out = ROOT / "checkpoints" / "wavelet_eqtransformer.pt"
    torch.save({"model_state_dict": model.state_dict(), "metrics": report}, ckpt_out)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_metrics_json(report, results_dir / "step2_wavelet_metrics.json")
    print(f"Saved Wavelet+EQTransformer checkpoint to: {ckpt_out}")
    print(f"Saved Step 2 metrics to: {out_file}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
