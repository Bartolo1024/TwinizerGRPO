"""Score floor-points episodes: reference rows + model completions (Phase 2, milestone 7).

    python scripts/vlm_benchmark.py --data data/vlm --splits val test_ood --modes points pose \
        [--completions results/vlm_bench/completions] [--out results/vlm_bench]

Reference rows (deterministic, one answer per episode, so pass@k = success rate for every k):
  nadir      tilt = roll = 0
  mean_pose  mean GT (tilt, roll) over the train split
  classical  ArUco markers + IPPE floor normal (fisheyetwin/vlm/classical.py), nadir if none detected
Model rows: every file <completions>/<model>__<split>__<mode>.jsonl with lines
  {"episode_id", "greedy": str, "samples": [str] * n}
pass@k is the unbiased estimator 1 - C(n-c, k) / C(n, k) over the n samples, averaged over episodes.
"""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import cv2
import numpy as np

from fisheyetwin.vlm.classical import classical_answer, classical_multi_answer
from fisheyetwin.vlm.multi import multi_reference, score_multi, score_multi_completion
from fisheyetwin.vlm.reward import reference_answer, score_answer, score_completion

KS = (1, 2, 4, 8, 16)
THS = ("10cm", "25cm", "50cm")
BIN_KEYS = ("tilt", "height", "texture", "structure", "clutter")


def pass_at_k(n, c, k):
    if n == 1:  # deterministic answer: repeating it k times gives the same result
        return float(c)
    if k > n:
        return float("nan")
    return 1.0 - comb(n - c, k) / comb(n, k) if n - c >= k else 1.0


def load(data, split):
    return [json.loads(l) for l in open(Path(data) / "episodes" / f"{split}.jsonl")]


def summarize(per_ep: list[dict]) -> dict:
    """per_ep: [{"samples": [score dicts], "greedy": score dict | None, "ep": episode}]"""
    out = {"n_episodes": len(per_ep)}
    s_all = [s for e in per_ep for s in e["samples"]]
    out["n_samples_per_episode"] = len(per_ep[0]["samples"]) if per_ep else 0
    out["format_fail_rate"] = float(np.mean([not s["format_ok"] for s in s_all]))
    out["degenerate_rate"] = float(np.mean([bool(s["degenerate"]) for s in s_all]))
    out["mean_reward"] = float(np.mean([s["reward"] for s in s_all]))
    out["median_point_err_m"] = float(np.median([s["max_point_err_m"] for s in s_all]))
    if per_ep and per_ep[0]["greedy"] is not None:
        g = [e["greedy"] for e in per_ep]
        out["greedy_reward"] = float(np.mean([s["reward"] for s in g]))
        out["greedy_format_fail_rate"] = float(np.mean([not s["format_ok"] for s in g]))
        for th in THS:
            out[f"greedy_success@{th}"] = float(np.mean([s[f"success@{th}"] for s in g]))
    for th in THS:
        for k in KS:
            vals = [pass_at_k(len(e["samples"]), sum(s[f"success@{th}"] for s in e["samples"]), k) for e in per_ep]
            out[f"pass@{k}@{th}"] = float(np.nanmean(vals)) if not all(np.isnan(vals)) else float("nan")
    return out


def breakdown(per_ep):
    out = {}
    for key in BIN_KEYS:
        groups = defaultdict(list)
        for e in per_ep:
            groups[e["ep"]["difficulty"][key]].append(e)
        out[key] = {v: {k: s[k] for k in ("n_episodes", "mean_reward", "pass@1@25cm", "pass@16@25cm", "format_fail_rate")
                        if k in s} for v, g in sorted(groups.items()) for s in [summarize(g)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--splits", nargs="+", default=["val", "test_ood"])
    ap.add_argument("--modes", nargs="+", default=["points", "pose"])
    ap.add_argument("--completions", default="results/vlm_bench/completions")
    ap.add_argument("--out", default="results/vlm_bench")
    ap.add_argument("--task", choices=["floor_points", "floor_map"], default="floor_points")
    a = ap.parse_args()
    if a.task == "floor_map":
        return main_floor_map(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = load(a.data, "train")
    mean_pose = {"tilt_deg": float(np.mean([e["gt"]["tilt_deg"] for e in train])),
                 "roll_deg": float(np.mean([e["gt"]["roll_deg"] for e in train]))}
    results = {"mean_pose_prior": mean_pose}
    for split in a.splits:
        eps = load(a.data, split)
        cls = {}
        for e in eps:
            c = classical_answer(cv2.imread(str(Path(a.data) / e["image"])), e)
            cls[e["episode_id"]] = c
        for mode in a.modes:
            rows = {}
            for name in ("nadir", "mean_pose", "classical"):
                per = []
                for e in eps:
                    if name == "nadir":
                        ans = reference_answer(e, mode, "nadir")
                    else:
                        p = mean_pose if name == "mean_pose" else cls[e["episode_id"]]
                        ans = reference_answer(e, mode, "pose", tilt_deg=p["tilt_deg"], roll_deg=p["roll_deg"])
                    s = score_answer(ans, e, mode)
                    per.append({"samples": [s], "greedy": s, "ep": e})
                rows[name] = {"summary": summarize(per), "bins": breakdown(per)}
                if name == "classical":
                    rows[name]["summary"]["marker_detect_rate"] = float(np.mean([cls[e["episode_id"]]["detected"] > 0 for e in eps]))
            for f in sorted(Path(a.completions).glob(f"*__{split}__{mode}.jsonl")):
                model = f.name.split("__")[0]
                byid = {e["episode_id"]: e for e in eps}
                per = []
                for line in open(f):
                    c = json.loads(line)
                    e = byid[c["episode_id"]]
                    per.append({"samples": [score_completion(t, e, mode) for t in c["samples"]],
                                "greedy": score_completion(c["greedy"], e, mode) if c.get("greedy") is not None else None,
                                "ep": e})
                rows[model] = {"summary": summarize(per), "bins": breakdown(per)}
            results[f"{split}/{mode}"] = rows
            print(f"\n## {split} / {mode} ({len(eps)} episodes)")
            print("| row | format fail | mean reward | " + " | ".join(f"pass@{k}@25cm" for k in KS) + " | pass@1 / @16 @10cm | pass@1 / @16 @50cm |")
            print("|---|---|---|" + "---|" * len(KS) + "---|---|")
            for name, r in rows.items():
                s = r["summary"]
                print(f"| {name} | {s['format_fail_rate']:.3f} | {s['mean_reward']:.3f} | "
                      + " | ".join(f"{s[f'pass@{k}@25cm']:.3f}" for k in KS)
                      + f" | {s['pass@1@10cm']:.3f} / {s['pass@16@10cm']:.3f} | {s['pass@1@50cm']:.3f} / {s['pass@16@50cm']:.3f} |")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))


def summarize_map(per):
    out = summarize(per)
    s_all = [s for e in per for s in e["samples"]]
    out["median_seam_err_m"] = float(np.nanmedian([s["seam_err_m"] for s in s_all]))
    return out


def main_floor_map(a):
    """Multi-image floor-map episodes: references nadir_stack (every image nadir at the origin) and
    classical (markers -> tilt/roll, SIFT + rigid RANSAC -> placement); completions files
    <model>__<split>_floor_map__<mode>.jsonl. Breakdown by number of images and OOD variant."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results_floor_map.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for split in a.splits:
        eps = load(a.data, f"{split}_floor_map")
        cls = {}
        for e in eps:
            imgs = [cv2.imread(str(Path(a.data) / im["image_path"])) for im in e["images"]]
            cls[e["episode_id"]] = classical_multi_answer(imgs, e)
        for mode in a.modes:
            rows = {}
            for name in ("nadir_stack", "classical"):
                per = []
                for e in eps:
                    if name == "nadir_stack":
                        ans = multi_reference(e, mode, "nadir_stack")
                    else:
                        ans = cls[e["episode_id"]]["answer"]
                        if mode == "points":  # pose answer -> points via its homographies
                            from fisheyetwin.vlm.multi import image_homography
                            from fisheyetwin.geometry.homography import apply_homography
                            ans = {"images": [{"points": apply_homography(image_homography(p, im, e, "pose", i)[0],
                                                                          np.asarray(im["points_px"], float)).tolist()}
                                              for i, (p, im) in enumerate(zip(ans["images"], e["images"]), start=1)]}
                        else:
                            ans = {"images": [{k: v for k, v in p.items() if k != "image"} for p in ans["images"]]}
                    sc = score_multi(ans, e, mode)
                    per.append({"samples": [sc], "greedy": sc, "ep": e})
                rows[name] = {"summary": summarize_map(per), "bins": breakdown_map(per)}
            rows["classical"]["summary"]["placed_frac"] = float(np.mean(
                [cls[e["episode_id"]]["placed"] / len(e["images"]) for e in eps]))
            for f in sorted(Path(a.completions).glob(f"*__{split}_floor_map__{mode}.jsonl")):
                byid = {e["episode_id"]: e for e in eps}
                per = []
                for line in open(f):
                    c = json.loads(line)
                    e = byid[c["episode_id"]]
                    per.append({"samples": [score_multi_completion(t, e, mode) for t in c["samples"]],
                                "greedy": score_multi_completion(c["greedy"], e, mode) if c.get("greedy") is not None else None,
                                "ep": e})
                rows[f.name.split("__")[0]] = {"summary": summarize_map(per), "bins": breakdown_map(per)}
            results[f"{split}/{mode}"] = rows
            print(f"\n## floor_map {split} / {mode} ({len(eps)} episodes)")
            print("| row | format fail | mean reward | median seam err m | pass@1 / @16 @25cm | pass@1 @10 / 25 / 50 cm |")
            print("|---|---|---|---|---|---|")
            for name, r in rows.items():
                s = r["summary"]
                print(f"| {name} | {s['format_fail_rate']:.3f} | {s['mean_reward']:.3f} | {s['median_seam_err_m']:.3f} | "
                      f"{s['pass@1@25cm']:.3f} / {s['pass@16@25cm']:.3f} | "
                      f"{s['pass@1@10cm']:.3f} / {s['pass@1@25cm']:.3f} / {s['pass@1@50cm']:.3f} |")
    path.write_text(json.dumps(results, indent=1, default=float))


def breakdown_map(per):
    out = {}
    for key, fn in (("n_images", lambda e: e["difficulty"]["n_images"]), ("ood_variant", lambda e: e.get("ood_variant") or "-")):
        groups = defaultdict(list)
        for e in per:
            groups[str(fn(e["ep"]))].append(e)
        out[key] = {v: {k: s[k] for k in ("n_episodes", "mean_reward", "pass@1@25cm", "median_seam_err_m")}
                    for v, g in sorted(groups.items()) for s in [summarize_map(g)]}
    return out


if __name__ == "__main__":
    main()
