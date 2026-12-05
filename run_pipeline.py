from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from data.prepare_dataset import DatasetConfig, build_mixed_batch
from evaluation import benchmark_eval
from evaluation.benchmark_eval import (
    EvalConfig,
    evaluate_predictions,
    extract_p_picks_from_probs,
)
from models.pwave_picker import PWavePickerNet
from preprocessing.signal_proc import SignalProcConfig, preprocess_seismogram


def build_or_load_batch(
    eq_h5: Path | None,
    noise_h5: Path | None,
    num_samples: int = 6,
    snr_db: float = 5.0,
    noise_only_ratio: float = 0.2,
    ds_cfg: DatasetConfig = DatasetConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(num_samples, dtype=np.int64)

    if eq_h5 is not None and noise_h5 is not None and eq_h5.exists() and noise_h5.exists():
        traces, _, true_p_samples, has_event = build_mixed_batch(
            eq_h5_path=eq_h5,
            noise_h5_path=noise_h5,
            indices=indices,
            snr_db=snr_db,
            noise_only_ratio=noise_only_ratio,
            cfg=ds_cfg,
        )
        return (
            np.asarray(traces, dtype=np.float32),
            np.asarray(true_p_samples, dtype=np.float32),
            np.asarray(has_event, dtype=bool),
        )

    rng = np.random.default_rng(ds_cfg.base_seed)
    n_len = int(ds_cfg.signal_len)
    traces = np.zeros((num_samples, n_len, 3), dtype=np.float32)
    true_p_samples = np.full((num_samples,), -1.0, dtype=np.float32)
    has_event = np.zeros((num_samples,), dtype=bool)

    t = np.arange(n_len, dtype=np.float32) / float(ds_cfg.fs)
    n_events = max(1, int(round(num_samples * (1.0 - noise_only_ratio))))

    for i in range(num_samples):
        noise = 0.2 * rng.standard_normal((n_len, 3)).astype(np.float32)
        if i < n_events:
            p_sample = int(rng.integers(low=int(0.2 * n_len), high=int(0.8 * n_len)))
            p_sec = p_sample / float(ds_cfg.fs)
            env = np.where(t >= p_sec, np.exp(-3.0 * np.maximum(0.0, t - p_sec)), 0.0)
            wave = 2.0 * env * np.sin(2.0 * np.pi * 7.0 * (t - p_sec))
            for ch in range(3):
                traces[i, :, ch] = noise[:, ch] + wave * (1.0 if ch == 0 else 0.5)
            true_p_samples[i] = float(p_sample)
            has_event[i] = True
        else:
            traces[i] = noise

    return traces, true_p_samples, has_event


def load_model_with_checkpoint(checkpoint_path: Path | None, device: torch.device) -> torch.nn.Module:
    model = PWavePickerNet().to(device)
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt)
    model.eval()
    return model


def transform_and_predict(
    traces: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    proc_cfg: SignalProcConfig = SignalProcConfig(),
) -> Tuple[np.ndarray, list[float]]:
    n_samples = traces.shape[0]
    processed = np.stack(
        [preprocess_seismogram(traces[i], cfg=proc_cfg) for i in range(n_samples)],
        axis=0,
    ).astype(np.float32)

    model.eval()
    probs_list = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for i in range(n_samples):
            x_i = torch.from_numpy(processed[i : i + 1]).to(device)
            t0 = time.perf_counter()
            logits = model(x_i)
            probs_i = torch.sigmoid(logits).squeeze(0).cpu().numpy().astype(np.float32)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            probs_list.append(probs_i)

    return np.stack(probs_list, axis=0), latencies_ms


def save_results_json(metrics: dict, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_fn = getattr(benchmark_eval, "save_metrics_json", None)
    if callable(save_fn):
        params = list(inspect.signature(save_fn).parameters.keys())
        if len(params) >= 2:
            try:
                save_fn(metrics, out_file)
                return
            except TypeError:
                pass
    out_file.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified P-wave picking pipeline.")
    parser.add_argument("--eq-h5", type=Path, default=None, help="Path to earthquake HDF5 file")
    parser.add_argument("--noise-h5", type=Path, default=None, help="Path to noise HDF5 file")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--noise-only-ratio", type=float, default=0.2)
    parser.add_argument("--prob-threshold", type=float, default=0.3)
    parser.add_argument("--min-distance", type=int, default=50)
    parser.add_argument("--tolerance-sec", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--experiment-name", type=str, default="pwave_pipeline_run")
    args = parser.parse_args()

    ds_cfg = DatasetConfig()
    proc_cfg = SignalProcConfig(fs=ds_cfg.fs)
    eval_cfg = EvalConfig(
        fs=ds_cfg.fs,
        prob_threshold=args.prob_threshold,
        min_distance_samples=args.min_distance,
        tolerance_sec=args.tolerance_sec,
    )

    traces, true_p_samples, has_event = build_or_load_batch(
        eq_h5=args.eq_h5,
        noise_h5=args.noise_h5,
        num_samples=args.num_samples,
        snr_db=args.snr_db,
        noise_only_ratio=args.noise_only_ratio,
        ds_cfg=ds_cfg,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_with_checkpoint(args.checkpoint, device=device)

    p_probs, latencies_ms = transform_and_predict(
        traces=traces,
        model=model,
        device=device,
        proc_cfg=proc_cfg,
    )

    pred_p_samples, _ = extract_p_picks_from_probs(p_probs, cfg=eval_cfg)
    metrics = evaluate_predictions(
        pred_p_samples=pred_p_samples,
        true_p_samples=true_p_samples,
        has_event=has_event,
        cfg=eval_cfg,
        inference_times_ms=latencies_ms,
        experiment_name=args.experiment_name,
    )

    out_file = args.output_dir / f"{args.experiment_name}.json"
    save_results_json(metrics, out_file)

    print("Saved JSON:", out_file)
    print("Metrics:")
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
