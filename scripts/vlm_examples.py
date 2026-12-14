"""Example figures for reports/: episode image, GT overlay (CCF 1 m grid + axes + GT point labels)
and, if given, the answers of reference rows / model completions projected into the image.

    python scripts/vlm_examples.py --data data/vlm --split val --n 6 [--completions FILE.jsonl --mode points]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fisheyetwin.vlm.parser import parse_completion
from fisheyetwin.vlm.reward import answer_homography, score_completion


def project_floor(Hinv, xy):
    p = np.column_stack([xy, np.ones(len(xy))]) @ Hinv.T
    ok = p[:, 2] > 1e-9
    out = np.full((len(xy), 2), np.nan)
    out[ok] = p[ok, :2] / p[ok, 2:3]
    return out


def draw_grid(img, H, color, extent=10, thick=1):
    Hinv = np.linalg.inv(np.asarray(H, float))
    s = np.linspace(-extent, extent, 400)
    for g in range(-extent, extent + 1):
        for line in (np.column_stack([np.full_like(s, g), s]), np.column_stack([s, np.full_like(s, g)])):
            px = project_floor(Hinv, line)
            ok = np.all(np.isfinite(px), 1) & np.all(np.abs(px) < 4000, 1)
            pts = px[ok].astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, color, 2 if g == 0 else thick, cv2.LINE_AA)
    o = project_floor(Hinv, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    if np.all(np.isfinite(o)) and np.all(np.abs(o) < 4000):
        o = o.astype(int)
        cv2.arrowedLine(img, tuple(o[0]), tuple(o[1]), (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.2)
        cv2.arrowedLine(img, tuple(o[0]), tuple(o[2]), (0, 200, 0), 2, cv2.LINE_AA, tipLength=0.2)


def panel(ep, data, answers=()):
    img = cv2.imread(str(Path(data) / ep["image"]))
    gt = img.copy()
    draw_grid(gt, ep["gt"]["H"], (255, 255, 255))
    for (u, v), (x, y) in zip(ep["points_px"], ep["gt"]["points_ccf"]):
        cv2.putText(gt, f"({x:.2f},{y:.2f})", (int(u) + 14, int(v) + 5), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(gt, f"({x:.2f},{y:.2f})", (int(u) + 14, int(v) + 5), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    d = ep["difficulty_values"]
    cv2.putText(gt, f"GT: h={ep['camera_height']:.2f} tilt={ep['gt']['tilt_deg']:.1f} roll={ep['gt']['roll_deg']:.1f}",
                (8, 22), 0, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(gt, f"{d['floor_texture']}, markers {d['markers_visible']}, boxes {d['box_pixel_frac']:.2f}",
                (8, 44), 0, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    tiles = [img, gt]
    for label, mode, text in answers:
        t = img.copy()
        ans, info = parse_completion(text, mode, ep["frame"])
        sc = score_completion(text, ep, mode)
        if ans is not None:
            H, why = answer_homography(ans, ep, mode)
            if H is not None:
                draw_grid(t, H, (255, 0, 255))
        cv2.putText(t, label[:40], (8, 22), 0, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
        msg = (f"format fail: {sc['format_error']}" if not sc["format_ok"] else
               f"degenerate: {sc['degenerate']}" if sc["degenerate"] else
               f"reward {sc['reward']:.2f} max pt err {sc['max_point_err_m']:.2f} m")
        cv2.putText(t, msg[:60], (8, 44), 0, 0.5, (255, 0, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--completions", nargs="*", default=[])
    ap.add_argument("--mode", default="points")
    ap.add_argument("--out", default="reports/vlm_examples")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eps = [json.loads(l) for l in open(Path(a.data) / "episodes" / f"{a.split}.jsonl")]
    comps = []
    for f in a.completions:
        comps.append((Path(f).name.split("__")[0], {c["episode_id"]: c for c in map(json.loads, open(f))}))
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # one episode per tilt bin first, then random
    picks = []
    for b in ("0-5", "5-15", "15+"):
        c = [e for e in eps if e["difficulty"]["tilt"] == b and (not comps or e["episode_id"] in comps[0][1])]
        if c:
            picks.append(c[rng.integers(len(c))])
    pool = [e for e in eps if not comps or e["episode_id"] in comps[0][1]]
    while len(picks) < min(a.n, len(pool)):
        e = pool[rng.integers(len(pool))]
        if e not in picks:
            picks.append(e)
    for ep in picks:
        answers = []
        for model, cmap in comps:
            c = cmap[ep["episode_id"]]
            answers.append((f"{model} greedy", a.mode, c["greedy"]))
            answers.append((f"{model} sample 0", a.mode, c["samples"][0]))
        name = f"{ep['episode_id']}_{a.mode}.jpg" if comps else f"{ep['episode_id']}.jpg"
        cv2.imwrite(str(out / name), panel(ep, a.data, answers), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out / name)


if __name__ == "__main__":
    main()
