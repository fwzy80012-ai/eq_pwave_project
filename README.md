# FusionEQTransformer - Seismic P-Wave Picking

High-precision seismic P-wave arrival picking built on **FusionEQTransformer** (Super Stage 1 joint fine-tuning), combining multi-resolution **Wavelet** and **STFT** representations with learned fusion weighting (alpha = 0.6206).

## Key Highlights (64 Evaluation Samples)

| Metric | Baseline | FusionEQTransformer (Super Stage 1) |
| :--- | :---: | :---: |
| **F1-Score** | 0.00 (0 TP, 64 FN) | **1.00** (64 TP, 0 FP, 0 FN) |
| **Precision / Recall** | 0.00 / 0.00 | **1.00** / **1.00** |
| **MAE / RMSE / Median AE** | - | **0.0217s** / 0.0239s / 0.0200s |
| **Avg / P95 Inference Time** | 30.80 ms / 41.73 ms | **40.54 ms** / 48.69 ms |
| **Noise Robustness (sigma <= 0.20)** | - | **F1 = 1.00** across 0.0, 0.05, 0.1, 0.2 |

## Architecture & Evaluation Figures

### 1. End-to-End Pipeline
![Pipeline Architecture](figures/pipeline_architecture.png)
*Multi-branch signal processing (**Wavelet** + **STFT**) fused inside FusionEQTransformer (Super Stage 1) to produce P-wave picks and confidence scores.*

### 2. Baseline vs. Super Stage 1
![Baseline vs Super Stage 1](figures/baseline_vs_super.png)
*Eliminates missed detections (F1: 0.0 -> 1.0) while maintaining sub-25ms timing error (MAE = 0.0217s) and ~40.5 ms average CPU inference.*

### 3. Gaussian Noise Robustness
![Noise Robustness](figures/noise_robustness.png)
*Sustains F1 = 1.0 and near-constant MAE (0.0217s - 0.0223s) from clean signals (sigma = 0.0) up to heavy noise (sigma = 0.20).*
