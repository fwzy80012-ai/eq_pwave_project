import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(".")
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

base_data = json.loads((RES / "baseline_metrics.json").read_text(encoding="utf-8"))
s1_data = json.loads((RES / "super_step1_metrics.json").read_text(encoding="utf-8"))
noise_data = json.loads((RES / "super_step3_noise_robustness.json").read_text(encoding="utf-8"))

# 1) Noise Robustness Figure
levels = noise_data["levels"]
sigmas = [item["noise_sigma"] for item in levels]
f1s = [item["F1_Score"] for item in levels]
maes = [item["MAE_sec"] for item in levels]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
fig.patch.set_facecolor("white")

ax1.plot(sigmas, f1s, marker="o", linewidth=2.4, markersize=7, color="#0F766E")
ax1.set_title("F1-Score Across Gaussian Noise Levels", fontsize=11, fontweight="bold", pad=10, color="#0F172A")
ax1.set_xlabel("Noise Sigma (σ)", fontsize=10, color="#334155")
ax1.set_ylabel("F1-Score", fontsize=10, color="#334155")
ax1.set_ylim(0.0, 1.15)
ax1.set_xticks(sigmas)
ax1.grid(True, linestyle="--", alpha=0.35)
for x, y in zip(sigmas, f1s):
    ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold", color="#0F766E")

ax2.plot(sigmas, maes, marker="s", linewidth=2.4, markersize=7, color="#1D4ED8")
ax2.set_title("P-Wave Timing MAE Across Noise Levels", fontsize=11, fontweight="bold", pad=10, color="#0F172A")
ax2.set_xlabel("Noise Sigma (σ)", fontsize=10, color="#334155")
ax2.set_ylabel("MAE (seconds)", fontsize=10, color="#334155")
ax2.set_ylim(0.0, max(maes) * 1.35)
ax2.set_xticks(sigmas)
ax2.grid(True, linestyle="--", alpha=0.35)
for x, y in zip(sigmas, maes):
    ax2.annotate(f"{y:.4f}s", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")

fig.suptitle("Super Stage 1 Noise Robustness (64 Samples)", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
plt.tight_layout()
plt.savefig(FIG / "noise_robustness.png", bbox_inches="tight")
plt.close()

# 2) Baseline vs Super Stage 1 Comparison
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4.2))
fig.patch.set_facecolor("white")

models = ["Baseline", "Super Stage 1"]
f1_vals = [float(base_data.get("F1_Score", 0.0)), float(s1_data.get("F1_Score", 0.0))]
colors_m = ["#94A3B8", "#0F766E"]

bars1 = ax1.bar(models, f1_vals, color=colors_m, width=0.52)
ax1.set_title("Detection F1-Score", fontsize=11, fontweight="bold", color="#0F172A")
ax1.set_ylim(0, 1.18)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
for b, v in zip(bars1, f1_vals):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

err_labels = ["MAE", "RMSE", "Median AE"]
err_vals = [
    float(s1_data.get("MAE_sec", 0.0)),
    float(s1_data.get("RMSE_sec", 0.0)),
    float(s1_data.get("Median_AE_sec", 0.0)),
]
bars2 = ax2.bar(err_labels, err_vals, color=["#2563EB", "#3B82F6", "#60A5FA"], width=0.52)
ax2.set_title("Super Stage 1 Timing Error (s)", fontsize=11, fontweight="bold", color="#0F172A")
ax2.set_ylim(0, max(err_vals) * 1.35 if max(err_vals) > 0 else 0.05)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
for b, v in zip(bars2, err_vals):
    ax2.text(b.get_x() + b.get_width()/2, v + max(err_vals)*0.03, f"{v:.4f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

lat_vals = [float(base_data.get("Avg_Inference_ms", 0.0)), float(s1_data.get("Avg_Inference_ms", 0.0))]
bars3 = ax3.bar(models, lat_vals, color=colors_m, width=0.52)
ax3.set_title("Avg Inference Time (ms)", fontsize=11, fontweight="bold", color="#0F172A")
ax3.set_ylim(0, max(lat_vals) * 1.3)
ax3.grid(axis="y", linestyle="--", alpha=0.35)
for b, v in zip(bars3, lat_vals):
    ax3.text(b.get_x() + b.get_width()/2, v + max(lat_vals)*0.03, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

fig.suptitle("Baseline vs. FusionEQTransformer (Super Stage 1)", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
plt.tight_layout()
plt.savefig(FIG / "baseline_vs_super.png", bbox_inches="tight")
plt.close()

# 3) Pipeline Architecture Diagram
fig, ax = plt.subplots(figsize=(12.5, 4.3))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")

def draw_box(x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155", title_color="#0F172A"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
                         facecolor=fc, edgecolor=ec, linewidth=1.5)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w/2, y + h*0.30, subtitle, ha="center", va="center", fontsize=8.0, color="#475569")
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)

def draw_arrow(x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#475569"))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 2.2, label, ha="center", va="center", fontsize=8.0, color="#334155", fontweight="bold")

alpha_val = s1_data.get("super_stage", {}).get("alpha_learned", 0.620645)

draw_box(2, 13, 15, 15, "Seismic Input", "3-Ch / 6000 Samples", fc="#F1F5F9", ec="#475569")
draw_box(22, 23, 18, 12, "Wavelet Branch", "Denoising / Multi-res", fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A")
draw_box(22, 6, 18, 12, "STFT / Spectral", "Time-Freq Features", fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A")
draw_box(45, 13, 21, 15, "FusionEQTransformer", f"Super Stage 1 (α={alpha_val:.4f})", fc="#ECFDF5", ec="#0F766E", title_color="#065F46")
draw_box(71, 13, 13, 15, "P-Pick & Conf", "Time + Score", fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E")
draw_box(87, 13, 11, 15, "Metrics", "F1=1.0 | ~0.02s", fc="#F8FAFC", ec="#0F172A")

draw_arrow(17.6, 22, 21.4, 28)
draw_arrow(17.6, 19, 21.4, 12)
draw_arrow(40.6, 28, 44.4, 22)
draw_arrow(40.6, 12, 44.4, 18)
draw_arrow(66.6, 20.5, 70.4, 20.5)
draw_arrow(84.6, 20.5, 86.4, 20.5)

ax.text(50, 39.5, "FusionEQTransformer (Super Stage 1) End-to-End Inference Pipeline",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

plt.tight_layout()
plt.savefig(FIG / "pipeline_architecture.png", bbox_inches="tight")
plt.close()

print("Saved figures to:", FIG.resolve())
