\# FusionEQTransformer (Wavelet + STFT + EQTransformer)



Enhanced P-wave arrival detection combining `db4` wavelet denoising, STFT spectral envelope features, and `FusionEQTransformer` (`Super Stage 1` joint fine-tuning).



\## Key Results

\- \*\*Detection Accuracy:\*\* Precision = `1.0`, Recall = `1.0`, F1 = `1.0` (`FP = 0`, `FN = 0`).

\- \*\*Timing Error:\*\* `MAE ≈ 0.0217s`.

\- \*\*Noise Robustness:\*\* Maintains `F1 = 1.0` across Gaussian noise levels up to `sigma = 0.20`.



\## Report

See \[`FINAL\_REPORT.md`](./FINAL\_REPORT.md) for full tuning and noise evaluation details.

