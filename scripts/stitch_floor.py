"""Stitch a scene's rectified images into one top-down floor mosaic using per-image floor homographies.

    python scripts/stitch_floor.py data/scene_0000 [--solution solutions/scene_0000_baseline_L0.json] [--res 0.02]

Each output pixel (floor cell) takes its colour from the image whose camera foot point is nearest
among the images that see the cell (least foreshortening). H maps rectified pixel -> floor (m), so
the mosaic is a perspective warp of each image with H_floor_px @ H. Boxes smear (they are not on
the floor plane): only the floor is geometrically correct.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fisheyetwin.geometry.cameras import EquidistantFisheye, Pinhole
from fisheyetwin.geometry.homography import apply_homography
from fisheyetwin.geometry.rectify import rectify_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--solution")
    ap.add_argument("--res", type=float, default=0.02)
    ap.add_argument("--frames", default="f00")
    ap.add_argument("--out")
    a = ap.parse_args()
    sd = Path(a.scene)
    homs = json.loads((sd / "gt" / "floor_homographies.json").read_text())
    cams = json.loads((sd / "gt" / "cameras.json").read_text())["images"]
    room = json.loads((sd / "gt" / "floorplan.json").read_text())["room"]
    K = Pinhole.from_dict(homs["K_rect"])
    Hs = homs["homographies"] if not a.solution else json.loads(Path(a.solution).read_text())["homographies"]
    W, L = room["width"], room["length"]
    m = 0.5
    Wp, Lp = int((W + 2 * m) / a.res), int((L + 2 * m) / a.res)
    # floor (m) -> mosaic px, y flipped so the image looks like a plan view
    T = np.array([[1 / a.res, 0, m / a.res], [0, -1 / a.res, (L + m) / a.res], [0, 0, 1]])
    mosaic = np.zeros((Lp, Wp, 3), np.uint8)
    best = np.full((Lp, Wp), np.inf, np.float32)
    yy, xx = np.mgrid[0:Lp, 0:Wp]
    fx = (xx + 0.5) * a.res - m
    fy = L + m - (yy + 0.5) * a.res
    ids = sorted(k for k in Hs if k.endswith(a.frames))
    for k in ids:
        fe = EquidistantFisheye.from_dict(cams[k]["intrinsics"])
        img = rectify_image(cv2.imread(str(sd / "images" / f"{k}.png")), fe, K)
        valid = rectify_image(np.full(img.shape[:2], 255, np.uint8), fe, K, interpolation=cv2.INTER_NEAREST)
        H = np.asarray(Hs[k], float)
        M = T @ H
        warped = cv2.warpPerspective(img, M, (Wp, Lp), flags=cv2.INTER_LINEAR)
        wv = cv2.warpPerspective(valid, M, (Wp, Lp), flags=cv2.INTER_NEAREST) > 0
        # keep only the floor side of the image's horizon, and cells within 12 m
        Hinv = np.linalg.inv(H)
        w = Hinv[2, 0] * fx + Hinv[2, 1] * fy + Hinv[2, 2]
        w0 = (Hinv @ np.array([*apply_homography(H, np.array([[K.cx, K.cy]]))[0], 1.0]))[2]
        foot = apply_homography(H, np.array([[K.cx, K.cy]]))[0]  # floor point on the optical axis
        d = np.hypot(fx - foot[0], fy - foot[1]).astype(np.float32)
        ok = wv & (np.sign(w) == np.sign(w0)) & (d < 12) & (d < best)
        mosaic[ok] = warped[ok]
        best[ok] = d[ok]
    out = Path(a.out or f"reports/stitch/{sd.name}_{'gt' if not a.solution else Path(a.solution).stem}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, f"{len(ids)} images, {Wp}x{Lp} px at {a.res} m/px, coverage {np.isfinite(best).mean():.3f}")


if __name__ == "__main__":
    main()
