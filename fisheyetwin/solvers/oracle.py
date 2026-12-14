"""Oracle solver: reads GT cameras, masks and depth (never gt/floor_homographies.json's H or
gt/floorplan.json) and recomputes both task outputs from geometry. Its near-perfect score
validates the GT pipeline and the rewards end to end.

Floor plan methods:
  "depth"   (default): unproject every box pixel with GT depth, group by instance id, fit a
            minimum-area rectangle to the XY of all surface points of each instance.
  "carving" / "contact" / "combined": masks-only methods (solvers/floorplan_methods.py) with GT
            poses. "combined" is the *masks-only oracle* used to normalise floor-plan rewards.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..exr import read_depth
from ..geometry.cameras import EquidistantFisheye, Pinhole
from ..geometry.homography import image_to_floor_homography
from ..geometry.rectify import rectify_image
from ..scene.sampler import LABEL_BOX0, LABEL_INVALID
from .floorplan_fit import boxes_from_points, carve_floorplan, fisheye_view, homography_view


class OracleSolver:
    name = "oracle"

    def __init__(self, cfg: dict, method: str = "depth", carving_res: float = 0.02, carving_view: str = "fisheye"):
        self.cfg, self.method, self.carving_res, self.carving_view = cfg, method, carving_res, carving_view

    def solve(self, scene_dir) -> dict:
        scene_dir = Path(scene_dir)
        cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
        K_rect = Pinhole.from_dict(json.loads((scene_dir / "gt" / "floor_homographies.json").read_text())["K_rect"])
        homs = {}
        for k, c in cams.items():
            homs[k] = image_to_floor_homography(K_rect.K, np.array(c["R_world_to_cam"]), np.array(c["t"])).tolist()
        method = self.method
        if method == "depth" and not (scene_dir / "depth").exists():
            method = "combined"  # best masks-only method
        if method == "depth":
            boxes = self._depth_boxes(scene_dir, cams)
        elif method == "carving" and self.carving_view == "rectified":
            boxes = self._carving_boxes(scene_dir, cams, homs, K_rect)
        else:
            boxes = masks_only_boxes(scene_dir, method, res=self.carving_res)
        return {"homographies": homs, "floorplan": {"boxes": boxes},
                "meta": {"solver": "oracle", "floorplan_method": method}}

    def _depth_boxes(self, scene_dir, cams):
        pts = defaultdict(list)
        for k, c in sorted(cams.items()):
            fe = EquidistantFisheye.from_dict(c["intrinsics"])
            mask = cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
            depth = read_depth(scene_dir / "depth" / f"{k}.exr")
            sel = (mask >= LABEL_BOX0) & (mask != LABEL_INVALID)
            v, u = np.nonzero(sel)
            rays, _ = fe.unproject(np.stack([u, v], 1).astype(float))
            P_cam = rays * depth[v, u][:, None]
            R, t = np.array(c["R_world_to_cam"]), np.array(c["t"])
            P = (P_cam - t) @ R
            labs = mask[v, u]
            for lab in np.unique(labs):
                pts[int(lab)].append(P[labs == lab])
        return boxes_from_points({lab: np.concatenate(p) for lab, p in pts.items()})

    def _carving_boxes(self, scene_dir, cams, homs, K_rect):
        views = []
        for k, c in sorted(cams.items()):
            fe = EquidistantFisheye.from_dict(c["intrinsics"])
            mask = cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
            if self.carving_view == "rectified":
                mask = rectify_image(mask, fe, K_rect, interpolation=cv2.INTER_NEAREST, border_value=LABEL_INVALID)
            lab = semantic_labels(mask)
            if self.carving_view == "rectified":
                views.append(homography_view(np.array(homs[k]), lab))
            else:
                views.append(fisheye_view(fe, np.array(c["R_world_to_cam"]), np.array(c["t"]), lab, np.array(homs[k])))
        return carve_floorplan(views, res=self.carving_res)


def semantic_labels(mask: np.ndarray, erode_floor: int = 1) -> np.ndarray:
    """Instance mask -> carving labels: 0 floor, 1 box, 2 wall, 255 ignore.

    Floor pixels within ``erode_floor`` px of another class are set to ignore, so that the
    half-pixel ambiguity at object boundaries never carves away a footprint.
    """
    lab = np.full(mask.shape, 255, np.uint8)
    floor = (mask == 0).astype(np.uint8)
    if erode_floor > 0:
        floor = cv2.erode(floor, np.ones((2 * erode_floor + 1,) * 2, np.uint8))
    lab[floor > 0] = 0
    lab[mask == 1] = 2
    lab[(mask >= LABEL_BOX0) & (mask != LABEL_INVALID)] = 1
    return lab


def masks_only_boxes(scene_dir, method: str = "combined", res: float = 0.02) -> list[dict]:
    """Masks-only floor plan with GT poses (pure carving settings)."""
    from .floorplan_methods import run_methods

    scene_dir = Path(scene_dir)
    cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
    fe = {k: EquidistantFisheye.from_dict(c["intrinsics"]) for k, c in cams.items()}
    poses = {k: (np.array(c["R_world_to_cam"]), np.array(c["t"])) for k, c in cams.items()}
    masks = {k: cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED) for k in cams}
    return run_methods(fe, poses, masks, methods=(method,), carve_kw={"res": res})[method]
