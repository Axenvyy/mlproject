#!/usr/bin/env python3
"""Figures for the DeepFense / ODSS report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("/home/arch/Documents/DeepFenseODSS/docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1d2b36"
BLUE = "#2c5f8a"
ORANGE = "#c26a2a"
GREY = "#8a949c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#c8d0d6",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#5b6670",
    "ytick.color": "#5b6670",
})


def architecture():
    fig, ax = plt.subplots(figsize=(7.9, 2.95), dpi=240)
    ax.set_xlim(0, 7.9)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    boxes = [
        (0.10, "Waveform", "4.04 s @ 16 kHz\nrepeat-padded", "frozen"),
        (2.08, "Frozen SSL encoder", "wav2vec2-base\nor WavLM-base\n≈95 M params · 768-d", "frozen"),
        (4.06, "Trained backend", "AASIST or Nes2Net\nplus linear head\n0.18–0.41 M params", "train"),
        (6.04, "Score", "logit(bonafide)\n− logit(spoof)", "out"),
    ]
    w, h, y = 1.76, 1.42, 0.72
    for x, title, sub, kind in boxes:
        face = {"frozen": "#eef2f5", "train": "#e6eff7", "out": "#ffffff"}[kind]
        edge = {"frozen": GREY, "train": BLUE, "out": GREY}[kind]
        style = (0, (3, 2)) if kind == "frozen" else "solid"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=face, edgecolor=edge, linewidth=1.2, linestyle=style))
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + 0.55, sub, ha="center", va="center",
                fontsize=9.2, color="#46515b", linespacing=1.4)

    for x in (1.88, 3.86, 5.84):
        ax.add_patch(FancyArrowPatch((x + 0.02, y + h / 2), (x + 0.20, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.3, color=BLUE))

    ax.text(0.10, 2.52, "Dashed grey = frozen (no gradients)      Blue = trained",
            fontsize=9.2, color="#5b6670")
    ax.text(0.10, 0.28, "The encoder stays fixed; only the backend and its linear head are optimised.",
            fontsize=9.2, color="#5b6670", style="italic")

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def best_candidate_curves():
    epochs = list(range(1, 11))
    eer = [27.79, 18.00, 15.16, 9.86, 9.48, 11.30, 9.00, 8.22, 7.73, 10.70]
    train = [0.6478, 0.4349, 0.3612, 0.3070, 0.2827, 0.2578, 0.2374, 0.2221, 0.2061, 0.2028]
    val = [0.5201, 0.4765, 0.7829, 0.2617, 0.2691, 0.5558, 0.2125, 0.5344, 0.1815, 0.2605]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.9, 3.8), dpi=240,
                               gridspec_kw={"width_ratios": [1.15, 1]})

    a.plot(epochs, eer, marker="o", markersize=6, linewidth=2.2, color=BLUE, zorder=3)
    a.fill_between(epochs, eer, 0, color=BLUE, alpha=0.07)
    best = 9
    a.scatter([best], [eer[best - 1]], s=100, color=ORANGE, zorder=4,
              edgecolor="white", linewidth=1.3)
    a.annotate(f"best epoch {best}\nEER {eer[best-1]:.2f}%",
               xy=(best, eer[best - 1]), xytext=(5.5, 13.6),
               fontsize=10, color=ORANGE,
               arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=0.9,
                               connectionstyle="arc3,rad=-0.2"))
    a.axvline(best, color=ORANGE, linestyle=":", linewidth=1.0, alpha=0.7)
    a.set_title("Validation EER", fontsize=12.5, fontweight="bold", loc="left", pad=8)
    a.set_xlabel("epoch", fontsize=11)
    a.set_ylabel("EER (%)", fontsize=11)
    a.set_xticks(epochs)
    a.tick_params(labelsize=10)
    a.set_ylim(5, 30)
    a.grid(alpha=0.22, linewidth=0.7)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    b.plot(epochs, train, marker="o", markersize=4.5, linewidth=2.0, color=BLUE, label="train loss")
    b.plot(epochs, val, marker="s", markersize=4.5, linewidth=2.0, color=ORANGE, label="val loss")
    b.set_title("Cross-entropy loss", fontsize=12.5, fontweight="bold", loc="left", pad=8)
    b.set_xlabel("epoch", fontsize=11)
    b.set_ylabel("loss", fontsize=11)
    b.set_xticks(epochs)
    b.tick_params(labelsize=10)
    b.grid(alpha=0.22, linewidth=0.7)
    b.legend(frameon=False, fontsize=9.5)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)

    fig.tight_layout(pad=1.2)
    fig.savefig(OUT / "best_candidate_epochs.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def vocoder_gap():
    fig, ax = plt.subplots(figsize=(7.8, 3.5), dpi=240)
    labels = ["ODSS test\nboth vocoders seen", "held-out\nFastPitch/HiFiGAN", "held-out\nVITS"]
    values = [0.85, 9.86, 17.95]
    colors = [BLUE, ORANGE, "#a33f2a"]
    bars = ax.bar(labels, values, width=0.52, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
    ax.axhline(7.38, linestyle="--", linewidth=1.1, color="#6b7780", zorder=2)
    ax.text(0.55, 18.6, "candidate 2, in-distribution (7.38%)",
            ha="left", va="center", fontsize=9, color="#6b7780")
    ax.plot([0.35, 0.95], [7.38, 7.38], color="#6b7780", linewidth=1.1, linestyle="--")
    ax.set_ylabel("test EER (%)", fontsize=11)
    ax.set_ylim(0, 21)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7, zorder=0)
    ax.tick_params(labelsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=1.0)
    fig.savefig(OUT / "vocoder_gap.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    best_candidate_curves()
    vocoder_gap()
    print("figures written to", OUT)
