"""Floor-map example figures: input images (top), stitched mosaic with GT homographies and with
the classical reference / a model completion (bottom).

    python scripts/vlm_map_examples.py --split val --n 4 [--completions FILE --mode pose]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fisheyetwin.vlm.classical import classical_multi_answer
from fisheyetwin.vlm.multi import image_homography, parse_multi, score_multi, stitch


def label(img, txt):
    cv2.putText(img, txt, (8, 24), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (8, 24), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def fit(img, h):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--completions")
    ap.add_argument("--mode", default="pose")
    ap.add_argument("--out", default="reports/vlm_floor_map_examples")
    a = ap.parse_args()
    eps = [json.loads(l) for l in open(Path(a.data) / "episodes" / f"{a.split}_floor_map.jsonl")]
    comp = {c["episode_id"]: c for c in map(json.loads, open(a.completions))} if a.completions else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for ep in [eps[i] for i in rng.choice(len(eps), a.n, replace=False)]:
        imgs = [cv2.imread(str(Path(a.data) / im["image_path"])) for im in ep["images"]]
        top = np.hstack([label(cv2.resize(im, (320, 320)), f"image {i + 1}") for i, im in enumerate(imgs)])
        gt_m, ext = stitch(ep, a.data, [im["gt"]["H"] for im in ep["images"]])
        panels = [(gt_m, "stitched with GT")]
        rows = [("classical", "pose", classical_multi_answer(imgs, ep)["answer"])]
        if ep["episode_id"] in comp:
            rows.append(("model greedy", a.mode, comp[ep["episode_id"]]["greedy"]))
        for name, mode, ans in rows:
            if isinstance(ans, str):
                ans, _ = parse_multi(ans, mode, len(ep["images"]), ep["frame"])
            else:
                ans = {"images": [{k: v for k, v in p.items() if k != "image"} for p in ans["images"]]}
            if ans is None:
                m, txt = np.zeros_like(gt_m), f"{name}: format failure"
            else:
                Hs = [image_homography(p, im, ep, mode, i)[0] for i, (p, im) in enumerate(zip(ans["images"], ep["images"]), 1)]
                m, _ = stitch(ep, a.data, Hs, extent=ext)
                s = score_multi(ans, ep, mode)
                txt = f"{name}: reward {s['reward']:.2f}, seam {s['seam_err_m']:.2f} m"
            panels.append((m, txt))
        h = 400
        bottom = np.hstack([label(fit(p, h), t) for p, t in panels])
        W = max(top.shape[1], bottom.shape[1])
        pad = lambda x: cv2.copyMakeBorder(x, 0, 0, 0, W - x.shape[1], cv2.BORDER_CONSTANT)
        fn = out / f"{ep['episode_id']}.jpg"
        cv2.imwrite(str(fn), np.vstack([pad(top), pad(bottom)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(fn)


if __name__ == "__main__":
    main()
