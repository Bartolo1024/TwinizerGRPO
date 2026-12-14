"""Reward distributions and pass@k for pose-mode SFT / base models on val (+ classical reference).

    python scripts/sft_report.py [--tags base_08b base_2b sft_08b_trace sft_2b_answer sft_2b_trace]

Reads results/vlm_bench/completions/<tag>__val__pose.jsonl, re-scores every sample with the
benchmark reward, and writes results/sft/summary.{json,md}, reports/sft/reward_hist.png,
reports/sft/pass_at_k.png.
"""

import argparse
import json
from math import comb
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fisheyetwin.vlm.classical import classical_answer
from fisheyetwin.vlm.parser import parse_completion
from fisheyetwin.vlm.reward import reference_answer, score_answer, score_completion

LABEL = {"base_08b": "Qwen3.5-0.8B base", "base_2b": "Qwen3.5-2B base", "sft_08b_trace": "0.8B SFT traces",
         "sft_2b_answer": "2B SFT answer-only", "sft_2b_trace": "2B SFT traces", "classical": "classical (markers)",
         "nadir": "dummy: straight down"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # validated categorical order
COLOR_OF = {"base_08b": COLORS[4], "base_2b": COLORS[1], "sft_08b_trace": COLORS[2], "sft_2b_answer": COLORS[3],
            "sft_2b_trace": COLORS[0]}  # colour follows the model, not its position in the list
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
THS = ("10cm", "25cm", "50cm")


def pass_at_k(n, c, k):
    if n == 1:
        return float(c)
    return 1.0 - comb(n - c, k) / comb(n, k) if n - c >= k else 1.0


def angle_errs(text, ep):
    ans, _ = parse_completion(text, "pose", ep["frame"])
    if ans is None:
        return None
    return abs(ans["tilt_deg"] - ep["gt"]["tilt_deg"]), abs(ans["roll_deg"] - ep["gt"]["roll_deg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--tags", nargs="+", default=["base_08b", "base_2b", "sft_08b_trace", "sft_2b_answer", "sft_2b_trace"])
    ap.add_argument("--completions", default="results/vlm_bench/completions")
    a = ap.parse_args()
    data = Path(a.data)
    eps = {json.loads(l)["episode_id"]: json.loads(l) for l in open(data / "episodes" / "val.jsonl")}
    rows = {}
    for tag in a.tags:
        f = Path(a.completions) / f"{tag}__val__pose.jsonl"
        if not f.exists():
            print("missing", f)
            continue
        per = []
        for line in open(f):
            c = json.loads(line)
            e = eps[c["episode_id"]]
            per.append({"samples": [score_completion(t, e, "pose") for t in c["samples"]],
                        "greedy": score_completion(c["greedy"], e, "pose"),
                        "angles": [angle_errs(t, e) for t in c["samples"]],
                        "tokens": c["tokens"]["samples"], "finish": c["finish"].get("samples")})
        rows[tag] = per
    per = []
    for e in eps.values():
        c = classical_answer(cv2.imread(str(data / e["image"])), e)
        s = score_answer(reference_answer(e, "pose", "pose", tilt_deg=c["tilt_deg"], roll_deg=c["roll_deg"]), e, "pose")
        per.append({"samples": [s], "greedy": s,
                    "angles": [(abs(c["tilt_deg"] - e["gt"]["tilt_deg"]), abs(c["roll_deg"] - e["gt"]["roll_deg"]))],
                    "tokens": [0], "finish": None})
    rows["classical"] = per
    per = []
    for e in eps.values():  # dummy: camera assumed to point straight down (tilt = roll = 0)
        s = score_answer(reference_answer(e, "pose", "nadir"), e, "pose")
        per.append({"samples": [s], "greedy": s, "angles": [(abs(e["gt"]["tilt_deg"]), abs(e["gt"]["roll_deg"]))],
                    "tokens": [0], "finish": None})
    rows["nadir"] = per

    summ = {}
    for tag, per in rows.items():
        S = [s for p in per for s in p["samples"]]
        n = len(per[0]["samples"])
        ang = [x for p in per for x in p["angles"] if x is not None]
        d = {"episodes": len(per), "samples_per_episode": n,
             "format_fail": float(np.mean([not s["format_ok"] for s in S])),
             "degenerate": float(np.mean([bool(s["degenerate"]) for s in S])),
             "zero_reward": float(np.mean([s["reward"] < 1e-3 for s in S])),
             "mean_reward": float(np.mean([s["reward"] for s in S])),
             "greedy_reward": float(np.mean([p["greedy"]["reward"] for p in per])),
             "median_tilt_err_deg": float(np.median([x[0] for x in ang])) if ang else None,
             "median_roll_err_deg": float(np.median([x[1] for x in ang])) if ang else None,
             "mean_sample_tokens": float(np.mean([t for p in per for t in p["tokens"]]))}
        for th in THS:
            d[f"greedy_success@{th}"] = float(np.mean([p["greedy"][f"success@{th}"] for p in per]))
            for k in (1, 2, 4, 8):
                if k <= n or n == 1:
                    d[f"pass@{k}@{th}"] = float(np.mean([pass_at_k(n, sum(s[f"success@{th}"] for s in p["samples"]), k)
                                                         for p in per]))
        summ[tag] = d
    out = Path("results/sft")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    hdr = ("| row | samples/ep | format fail | degenerate | reward = 0 | mean reward | greedy reward | "
           "pass@1 / pass@8 @10cm | @25cm | @50cm | median tilt / roll err (deg) | mean tokens |")
    lines = [hdr, "|" + "---|" * 12]
    for tag, d in summ.items():
        pk = lambda th: f"{d[f'pass@1@{th}']:.3f} / {d.get(f'pass@8@{th}', d[f'pass@1@{th}']):.3f}"
        te = "—" if d["median_tilt_err_deg"] is None else f"{d['median_tilt_err_deg']:.1f} / {d['median_roll_err_deg']:.1f}"
        lines.append(f"| {LABEL.get(tag, tag)} | {d['samples_per_episode']} | {d['format_fail']:.3f} | {d['degenerate']:.3f} | "
                     f"{d['zero_reward']:.3f} | {d['mean_reward']:.3f} | {d['greedy_reward']:.3f} | {pk('10cm')} | "
                     f"{pk('25cm')} | {pk('50cm')} | {te} | {d['mean_sample_tokens']:.0f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # reward histograms: small multiples, one series per panel
    rep = Path("reports/sft")
    rep.mkdir(parents=True, exist_ok=True)
    tags = [t for t in rows if t != "nadir"]
    fig, axes = plt.subplots(1, len(tags), figsize=(3.0 * len(tags), 3.0), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, tag in zip(np.atleast_1d(axes), tags):
        r = np.array([s["reward"] for p in rows[tag] for s in p["samples"]])
        w = np.full(len(r), 1 / len(r))
        ax.hist(r, bins=bins, weights=w, color=COLORS[0], edgecolor="white", linewidth=2)
        d = summ[tag]
        ax.set_title(LABEL.get(tag, tag), fontsize=10, color=INK)
        ax.text(0.97, 0.95, f"mean {d['mean_reward']:.2f}\nformat fail {d['format_fail']:.0%}\nreward 0: {d['zero_reward']:.0%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        ax.set_xlabel("reward per sample", fontsize=9, color=INK2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    np.atleast_1d(axes)[0].set_ylabel("share of samples", fontsize=9, color=INK2)
    fig.suptitle("Pose mode, val (360 episodes): reward = exp(-mean floor error / 0.25 m)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(rep / "reward_hist.png", dpi=150)

    # pass@k at 25 cm, direct-labelled lines; classical as a reference line
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = [1, 2, 4, 8]
    model_tags = [t for t in tags if t not in ("classical", "nadir")]
    ends = []
    for tag in model_tags:
        y = [summ[tag][f"pass@{k}@25cm"] for k in ks]
        ax.plot(ks, y, color=COLOR_OF[tag], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=2)
        ends.append([y[-1], f"{LABEL[tag]}  {y[-1]:.2f}", COLOR_OF[tag]])
    cn = summ["nadir"]["pass@1@25cm"]
    ax.axhline(cn, color=INK2, linewidth=1, linestyle=(0, (1, 2)))
    ends.append([cn, f"dummy: straight down  {cn:.2f}", INK2])
    ends.sort()
    ends[0][0] = max(ends[0][0], 0.035)  # keep the lowest label off the x axis
    for i in range(1, len(ends)):  # spread end labels so they never overlap (min gap 0.045)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for (yl, text, col), tag in zip(ends, [None] * len(ends)):
        ax.plot([8.6, 9.6], [yl, yl], color=col, linewidth=2)
        ax.text(10.2, yl, text, va="center", fontsize=8, color=INK)
    c = summ["classical"]["pass@1@25cm"]
    ax.axhline(c, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1, c + 0.015, f"classical (markers, deterministic) {c:.2f}", fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlim(0.9, 30)
    ax.set_ylim(0, 1)
    ax.set_xlabel("k (samples per episode, temperature 1.0)", fontsize=9, color=INK2)
    ax.set_ylabel("pass@k: all 4 points within 25 cm", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title("Pose mode, val: pass@k at 25 cm", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(rep / "pass_at_k.png", dpi=150)


if __name__ == "__main__":
    main()
