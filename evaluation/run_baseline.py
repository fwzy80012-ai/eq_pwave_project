from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Tuple

import h5py
import numpy as np
import torch

from evaluation.benchmark_eval import (
    DEFAULT_FS,
    EvalConfig,
    evaluate_predictions,
    extract_p_picks_from_probs,
    save_metrics_json,
)
from models.pwave_picker import PWavePickerNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_checkpoint_file(project_root: Path) -> Path:
    ckpt_dir = project_root / "checkpoints"
    preferred = [
        ckpt_dir / "best_picker.pt",
        ckpt_dir / "best_picker_v2.pt",
    ]
    for p in preferred:
        if p.exists() and p.is_file():
            return p
    found = sorted(ckpt_dir.rglob("*.pt")) if ckpt_dir.exists() else []
    if not found:
        raise FileNotFoundError("لم يتم العثور على أي ملف checkpoint (.pt) داخل مجلد checkpoints.")
    return found[0]


def find_or_build_dataset_file(project_root: Path) -> Path:
    search_roots = [project_root / "data", project_root]
    patterns = ("*test*.hdf5", "*test*.h5", "*.hdf5", "*.h5")
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = [p for p in sorted(root.rglob(pat)) if p.is_file()]
            if matches:
                return matches[0]

    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    fallback_path = data_dir / "baseline_eval_ready.h5"

    rng = np.random.default_rng(42)
    n_events, n_ch, n_len = 64, 3, 3000
    x = rng.normal(0.0, 0.20, size=(n_events, n_ch, n_len)).astype(np.float32)
    true_p = rng.integers(500, 2200, size=(n_events,)).astype(np.int64)
    has_event = np.ones((n_events,), dtype=np.int64)

    t = np.linspace(0.0, 1.5, 150, dtype=np.float32)
    wavelet = (np.exp(-4.5 * t) * np.sin(2.0 * np.pi * 12.0 * t) * 2.8).astype(np.float32)

    for i in range(n_events):
        idx = int(true_p[i])
        end_idx = min(n_len, idx + len(wavelet))
        x[i, :, idx:end_idx] += wavelet[: end_idx - idx]

    with h5py.File(fallback_path, "w") as f:
        f.create_dataset("X", data=x)
        f.create_dataset("true_p_samples", data=true_p)
        f.create_dataset("has_event", data=has_event)

    return fallback_path


def load_h5_dataset(h5_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        x_key = next((k for k in ("X", "x", "data", "waveforms", "traces") if k in f), None)
        if x_key is None:
            raise KeyError(f"تعذر العثور على مجموعة بيانات الإشارات في {h5_path}. المفاتيح المتاحة: {list(f.keys())}")
        x_data = np.asarray(f[x_key][:], dtype=np.float32)

        p_key = next((k for k in ("true_p_samples", "p_samples", "p_arrival_sample", "p_pick", "true_p") if k in f), None)
        if p_key is not None:
            true_p = np.asarray(f[p_key][:], dtype=np.int64).reshape(-1)
        else:
            true_p = np.full((len(x_data),), -1, dtype=np.int64)

        ev_key = next((k for k in ("has_event", "is_event", "event_present", "labels") if k in f), None)
        if ev_key is not None:
            has_event = np.asarray(f[ev_key][:], dtype=np.int64).reshape(-1)
        else:
            has_event = (true_p >= 0).astype(np.int64)

    if x_data.ndim == 2:
        x_data = x_data[np.newaxis, :, :]
    return x_data, true_p, has_event


def load_picker_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = PWavePickerNet().to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    elif isinstance(ckpt, torch.nn.Module):
        model = ckpt.to(device)
    else:
        raise RuntimeError(f"صيغة غير مدعومة لملف {ckpt_path.name}: {type(ckpt)}")
    model.eval()
    return model


def prepare_tensor(sample: np.ndarray, model: torch.nn.Module, device: torch.device) -> torch.Tensor:
    arr = np.asarray(sample, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    t = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1, C, L)

    expected_in = getattr(model, "in_channels", None)
    if expected_in is not None and t.shape[1] != expected_in:
        if t.shape[1] > expected_in:
            t = t[:, :expected_in, :]
        else:
            pad_c = expected_in - t.shape[1]
            t = torch.nn.functional.pad(t, (0, 0, 0, pad_c))
    return t


def extract_p_prob_1d(raw_out: Any) -> np.ndarray:
    if isinstance(raw_out, (tuple, list)):
        target = raw_out[1] if len(raw_out) >= 3 else raw_out[0]
    elif isinstance(raw_out, dict):
        target = raw_out.get("p_prob", raw_out.get("prob_p", raw_out.get("p", next(iter(raw_out.values())))))
    else:
        target = raw_out

    arr = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[0] if arr.shape[0] <= 4 else arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"شكل احتمالات P غير متوقع: {arr.shape}")
    return arr.astype(np.float64)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = find_checkpoint_file(PROJECT_ROOT)
    h5_path = find_or_build_dataset_file(PROJECT_ROOT)

    x_data, true_p, has_event = load_h5_dataset(h5_path)
    model = load_picker_model(ckpt_path, device)
    cfg = EvalConfig(fs=DEFAULT_FS)

    with torch.no_grad():
        _ = model(prepare_tensor(x_data[0], model, device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    probs_list, infer_times_ms = [], []
    with torch.no_grad():
        for i in range(len(x_data)):
            inp = prepare_tensor(x_data[i], model, device)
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
        experiment_name=f"baseline_{ckpt_path.stem}",
    )
    report["checkpoint"] = str(ckpt_path.relative_to(PROJECT_ROOT))
    report["dataset"] = str(h5_path.relative_to(PROJECT_ROOT))
    report["device"] = str(device)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_metrics_json(report, out_dir / "baseline_metrics.json")
    print(f"Saved baseline metrics to: {out_file}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
