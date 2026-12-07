from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, List, Tuple

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.benchmark_eval import (
    EvalConfig,
    evaluate_predictions,
    extract_p_picks_from_probs,
    save_metrics_json,
)
from models.pwave_picker import PWavePickerNet


def find_checkpoint(project_root: Path) -> Path:
    candidates = [
        project_root / "checkpoints" / "best_picker.pt",
        project_root / "checkpoints" / "best_picker_v2.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    found = sorted((project_root / "checkpoints").rglob("*.pt")) if (project_root / "checkpoints").exists() else []
    if not found:
        raise FileNotFoundError("لم يتم العثور على أي ملف .pt داخل checkpoints/")
    return found[0]


def find_dataset_file(project_root: Path) -> Path:
    search_roots = [project_root / "data", project_root]
    patterns = ("*test*.hdf5", "*test*.h5", "*.hdf5", "*.h5")
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = [p for p in sorted(root.rglob(pat)) if p.is_file()]
            if matches:
                return matches[0]
    raise FileNotFoundError("لم يتم العثور على أي ملف بيانات (.h5 أو .hdf5) داخل المشروع.")


def load_picker_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = PWavePickerNet().to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    elif isinstance(ckpt, torch.nn.Module):
        model = ckpt.to(device)
    else:
        raise RuntimeError(f"نوع غير متوقع داخل {ckpt_path.name}: {type(ckpt)}")
    model.eval()
    return model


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
        raise ValueError(f"تعذر تحويل مخرج P إلى متجه 1D، الشكل الناتج: {arr.shape}")
    return arr.astype(np.float64)


def _collect_h5_datasets(obj: h5py.Group | h5py.File, out: List[h5py.Dataset]) -> None:
    for _, item in obj.items():
        if isinstance(item, h5py.Dataset):
            out.append(item)
        elif isinstance(item, h5py.Group):
            _collect_h5_datasets(item, out)


def load_dataset_h5(h5_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    traces, true_p, has_event = [], [], []
    with h5py.File(h5_path, "r") as f:
        datasets: List[h5py.Dataset] = []
        grp = f["data"] if "data" in f and isinstance(f["data"], h5py.Group) else f
        _collect_h5_datasets(grp, datasets)
        if not datasets and grp is not f:
            _collect_h5_datasets(f, datasets)

        for ds in datasets:
            arr = np.asarray(ds, dtype=np.float32)
            if arr.ndim != 2:
                continue
            if arr.shape == (3, 6000):
                arr = arr.T
            traces.append(arr)

            p_sample = ds.attrs.get(
                "p_arrival_sample",
                ds.attrs.get("p_pick", ds.attrs.get("p_sample", ds.attrs.get("itp", -1))),
            )
            try:
                p_val = float(p_sample)
            except Exception:
                p_val = -1.0

            ev = bool(p_val >= 0)
            has_event.append(ev)
            true_p.append(p_val if ev else -1.0)

    if not traces:
        raise ValueError(f"لم يتم العثور على إشارات 2D صالحة داخل {h5_path}")
    return np.stack(traces, axis=0), np.asarray(true_p, dtype=np.float64), np.asarray(has_event, dtype=bool)


def prepare_tensor(sample: np.ndarray, model: torch.nn.Module, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(sample).float()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    try:
        first_conv = next((m for m in model.modules() if isinstance(m, torch.nn.Conv1d)), None)
        if first_conv is not None and x.shape[-1] == first_conv.in_channels and x.shape[1] != first_conv.in_channels:
            x = x.permute(0, 2, 1)
    except Exception:
        pass
    return x.to(device)


def main() -> None:
    cfg = EvalConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = find_checkpoint(PROJECT_ROOT)
    h5_path = find_dataset_file(PROJECT_ROOT)
    model = load_picker_model(ckpt_path, device)
    x_data, true_p, has_event = load_dataset_h5(h5_path)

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

    out_file = save_metrics_json(report, PROJECT_ROOT / "results" / "baseline_metrics.json")
    print(f"Saved baseline metrics to: {out_file}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
