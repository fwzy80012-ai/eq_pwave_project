from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.prepare_dataset import DatasetConfig, build_mixed_batch
from models.pwave_picker import PWavePickerNet
from preprocessing.signal_proc import SignalProcConfig, preprocess_seismogram


def make_synthetic_batch(
    num_samples: int,
    snr_db: float,
    noise_only_ratio: float,
    ds_cfg: DatasetConfig,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_len = int(ds_cfg.signal_len)
    fs = float(ds_cfg.fs)
    traces = np.zeros((num_samples, n_len, 3), dtype=np.float32)
    true_p = np.full((num_samples,), -1.0, dtype=np.float32)
    has_event = np.zeros((num_samples,), dtype=bool)

    t = np.arange(n_len, dtype=np.float32) / fs
    n_events = max(1, int(round(num_samples * (1.0 - noise_only_ratio))))
    amp_scale = float(10.0 ** (snr_db / 20.0))

    for i in range(num_samples):
        noise = rng.standard_normal((n_len, 3)).astype(np.float32)
        if i < n_events:
            p_idx = int(rng.integers(low=int(0.15 * n_len), high=int(0.85 * n_len)))
            p_sec = p_idx / fs
            env = np.where(t >= p_sec, np.exp(-4.0 * np.maximum(0.0, t - p_sec)), 0.0)
            wave = amp_scale * env * np.sin(2.0 * np.pi * 8.0 * (t - p_sec))
            ch_weights = np.array([1.0, 0.7, 0.5], dtype=np.float32)
            for c in range(3):
                traces[i, :, c] = noise[:, c] + wave * ch_weights[c]
            true_p[i] = float(p_idx)
            has_event[i] = True
        else:
            traces[i] = noise

    return traces, true_p, has_event


def make_targets(
    n_samples: int,
    n_len: int,
    true_p: np.ndarray,
    has_event: np.ndarray,
    sigma_samples: float = 12.0,
) -> np.ndarray:
    targets = np.zeros((n_samples, n_len), dtype=np.float32)
    x = np.arange(n_len, dtype=np.float32)
    for i in range(n_samples):
        if has_event[i] and true_p[i] >= 0:
            center = float(true_p[i])
            g = np.exp(-0.5 * ((x - center) / sigma_samples) ** 2)
            targets[i] = np.clip(g, 0.0, 1.0)
    return targets


def load_batch(
    eq_h5: Path | None,
    noise_h5: Path | None,
    num_samples: int,
    snr_db: float,
    noise_only_ratio: float,
    ds_cfg: DatasetConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if eq_h5 is not None and noise_h5 is not None and eq_h5.exists() and noise_h5.exists():
        indices = np.arange(num_samples, dtype=np.int64)
        traces, _, true_p, has_event = build_mixed_batch(
            eq_h5_path=eq_h5,
            noise_h5_path=noise_h5,
            indices=indices,
            snr_db=snr_db,
            noise_only_ratio=noise_only_ratio,
            cfg=ds_cfg,
        )
        return (
            np.asarray(traces, dtype=np.float32),
            np.asarray(true_p, dtype=np.float32),
            np.asarray(has_event, dtype=bool),
        )
    return make_synthetic_batch(num_samples, snr_db, noise_only_ratio, ds_cfg, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PWavePickerNet and save best checkpoint.")
    parser.add_argument("--eq-h5", type=Path, default=None)
    parser.add_argument("--noise-h5", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--noise-only-ratio", type=float, default=0.2)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/best_picker.pt"))
    args = parser.parse_args()

    ds_cfg = DatasetConfig()
    proc_cfg = SignalProcConfig(fs=ds_cfg.fs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    traces, true_p, has_event = load_batch(
        eq_h5=args.eq_h5,
        noise_h5=args.noise_h5,
        num_samples=args.num_samples,
        snr_db=args.snr_db,
        noise_only_ratio=args.noise_only_ratio,
        ds_cfg=ds_cfg,
        seed=101,
    )

    processed = np.stack(
        [preprocess_seismogram(traces[i], cfg=proc_cfg) for i in range(traces.shape[0])],
        axis=0,
    ).astype(np.float32)
    targets = make_targets(
        n_samples=processed.shape[0],
        n_len=processed.shape[1],
        true_p=true_p,
        has_event=has_event,
    )

    x_tensor = torch.from_numpy(processed)
    y_tensor = torch.from_numpy(targets)

    model = PWavePickerNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    n = x_tensor.shape[0]
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        steps = 0

        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = x_tensor[idx].to(device)
            yb = y_tensor[idx].to(device)

            optimizer.zero_grad()
            logits = model(xb)
            if logits.shape != yb.shape:
                logits = logits.squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            steps += 1

        avg_loss = epoch_loss / max(1, steps)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_loss": best_loss,
                    "epoch": epoch,
                },
                args.save_path,
            )
        if epoch % 3 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.5f} | Best: {best_loss:.5f}")

    print("Saved best checkpoint to:", args.save_path)


if __name__ == "__main__":
    main()
