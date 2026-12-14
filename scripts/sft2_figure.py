"""Figure: validation mean reward per SFT run (pose mode, Qwen3.5-0.8B) vs the classical and dummy baselines.

    python scripts/sft2_figure.py   # reads results/sft/summary.json, results/sft2/scores.json

Writes reports/sft2/progress.png. Every number comes from those files (mean reward per sampled completion on val).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BAR = "#191919", "#666666", "#e6e6e6", "#257de0"


def main():
    r1 = json.load(open("results/sft/summary.json"))
    r2 = json.load(open("results/sft2/scores.json"))
    rows = [("base model, no training", r1["base_08b"]["mean_reward"]),
            ("SFT, vision tower frozen", r1["sft_08b_trace"]["mean_reward"]),
            ("SFT + full vision fine-tune", r2["e2_08b_vfull"]["mean_reward"]),
            ("SFT + vision LoRA", r2["e1_08b_vlora"]["mean_reward"]),
            ("SFT + vision LoRA, 2x data,\nflip augmentation, 2 epochs", r2["e3_08b_vlora_x_aug_2ep"]["mean_reward"])]
    classical, dummy = r1["classical"]["mean_reward"], r1["nadir"]["mean_reward"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    y = range(len(rows))
    ax.barh(list(y), [v for _, v in rows], height=0.56, color=BAR)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), [n for n, _ in rows], fontsize=9, color=INK)
    for x, ls, name, side in ((classical, "--", f"classical (markers) {classical:.3f}", "right"),
                              (dummy, ":", f"dummy: straight down {dummy:.3f}", "left")):
        ax.axvline(x, color=INK2, ls=ls, lw=1.2)
        ax.text(x + (0.006 if side == "left" else -0.006), len(rows) - 0.45, name, fontsize=8.5, color=INK2,
                va="bottom", ha=side)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.5, len(rows) + 0.1)
    ax.set_xlabel("mean reward per sample, val (360 episodes); reward = exp(-mean floor error / 0.25 m)",
                  fontsize=8.5, color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
    ax.set_title("Qwen3.5-0.8B, pose estimation from one image: SFT on ground-truth reasoning traces",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    out = Path("reports/sft2")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "progress.png", dpi=150)


if __name__ == "__main__":
    main()
