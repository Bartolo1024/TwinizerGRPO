"""Validate the mask-based observable-floor map against exact ray casting (GT geometry)."""
import json
import sys

import cv2
import numpy as np

from fisheyetwin.gt.floorplan import rasterize_boxes
from fisheyetwin.gt.observability import compute_observability, exact_visibility

scene = sys.argv[1]
counts, fr = compute_observability(scene)
fp = json.load(open(f"{scene}/gt/floorplan.json"))
spec = json.load(open(f"{scene}/scene_spec.json"))
cams = json.load(open(f"{scene}/gt/cameras.json"))["images"]
foot = rasterize_boxes(fp["boxes"], fr) > 0
ring = cv2.dilate(foot.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~foot  # 10 cm band
rng = np.random.default_rng(0)
cells = fr.cell_centers().reshape(-1, 2)
res = {}
for name, region in [("free (all)", ~foot), ("free within 10 cm of a footprint", ring), ("footprint", foot)]:
    idx = rng.choice(np.flatnonzero(region.ravel()), 1500, replace=False)
    ex = exact_visibility(cells[idx], cams, spec) > 0
    mk = counts.ravel()[idx] > 0
    res[name] = {"n": len(idx), "agree": float((ex == mk).mean()), "mask_yes_exact_no": int((mk & ~ex).sum()),
                 "mask_no_exact_yes": int((~mk & ex).sum()), "exact_visible_frac": float(ex.mean())}
    print(name, res[name])
print("room fraction unobserved free floor:", float(((counts == 0) & ~foot).mean()))
