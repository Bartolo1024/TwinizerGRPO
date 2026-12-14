"""Score pose-mode completions (val) of SFT runs: reward, success, angle errors and nadir-pixel error.

    python scripts/sft_score.py --completions results/sft2/completions --tags e1 e2 ... [--out results/sft2/scores.json]

Nadir-pixel error: the trace's "about pixel (u, v)" vs the GT nadir pixel (traces.nadir_pixel); this is the
perception step, separate from the arithmetic that follows it. Greedy completion and all samples are scored.
"""

import argparse
import json
import re
from math import comb
from pathlib import Path

import numpy as np

from fisheyetwin.vlm.parser import parse_completion
from fisheyetwin.vlm.reward import score_completion
from fisheyetwin.vlm.traces import nadir_pixel

PIX = re.compile(r"pixel \((-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\)")


def pass_at_k(n, c, k):
    return 1.0 - comb(n - c, k) / comb(n, k) if n - c >= k else 1.0


def nadir_err(text, ep):
    m = PIX.search(text)
    if not m:
        return None
    u, v = nadir_pixel(ep)
    return float(np.hypot(float(m.group(1)) - u, float(m.group(2)) - v))


def angles(text, ep):
    ans, _ = parse_completion(text, "pose", ep["frame"])
    if ans is None:
        return None
    return abs(ans["tilt_deg"] - ep["gt"]["tilt_deg"]), abs(ans["roll_deg"] - ep["gt"]["roll_deg"])


def score_file(fn, eps):
    G, S, NG, NS, AG = [], [], [], [], []
    for line in open(fn):
        c = json.loads(line)
        e = eps[c["episode_id"]]
        G.append(score_completion(c["greedy"], e, "pose"))
        S.append([score_completion(t, e, "pose") for t in c["samples"]])
        NG.append(nadir_err(c["greedy"], e))
        NS += [nadir_err(t, e) for t in c["samples"]]
        AG.append(angles(c["greedy"], e))
    n = len(S[0])
    flat = [s for p in S for s in p]
    med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
    d = {"episodes": len(G), "samples_per_ep": n,
         "format_fail": float(np.mean([not s["format_ok"] for s in flat])),
         "mean_reward": float(np.mean([s["reward"] for s in flat])),
         "greedy_reward": float(np.mean([g["reward"] for g in G])),
         "greedy_median_nadir_px": med(NG), "sample_median_nadir_px": med(NS),
         "greedy_median_tilt_err": med([a[0] if a else None for a in AG]),
         "greedy_median_roll_err": med([a[1] if a else None for a in AG])}
    for th in ("10cm", "25cm", "50cm"):
        d[f"greedy_success@{th}"] = float(np.mean([g[f"success@{th}"] for g in G]))
        d[f"pass@1@{th}"] = float(np.mean([pass_at_k(n, sum(s[f"success@{th}"] for s in p), 1) for p in S]))
        d[f"pass@{n}@{th}"] = float(np.mean([pass_at_k(n, sum(s[f"success@{th}"] for s in p), n) for p in S]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--completions", default="results/sft2/completions")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    eps = {json.loads(l)["episode_id"]: json.loads(l) for l in open(Path(a.data) / "episodes" / f"{a.split}.jsonl")}
    res = {}
    for t in a.tags:
        fn = Path(a.completions) / f"{t}__{a.split}__pose.jsonl"
        if fn.exists():
            res[t if a.split == "val" else f"{t}@{a.split}"] = score_file(fn, eps)
        else:
            print("missing", fn)
    cols = ["format_fail", "mean_reward", "greedy_reward", "pass@1@25cm", "greedy_success@25cm",
            "greedy_median_nadir_px", "sample_median_nadir_px", "greedy_median_tilt_err", "greedy_median_roll_err"]
    print("| tag | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for t, d in res.items():
        print(f"| {t} | " + " | ".join("—" if d[c] is None else f"{d[c]:.3f}" for c in cols) + " |")
    if a.out:
        old = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
        old.update(res)
        Path(a.out).write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
