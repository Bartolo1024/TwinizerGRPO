"""Ground truth loaded once per scene and pre-processed for fast, repeated reward evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..geometry.cameras import EquidistantFisheye, Pinhole, pixel_grid
from ..geometry.homography import apply_homography
from ..geometry.rectify import rectify_maps
from ..gt.floorplan import RasterFrame, rasterize_boxes
from ..gt.observability import load_observability
from ..scene.sampler import LABEL_FLOOR


@dataclass
class GTContext:
    scene_dir: Path
    image_ids: list[str]
    K_rect: Pinhole
    gt_H: dict[str, np.ndarray]
    eval_pixels: dict[str, np.ndarray]   # rectified pixels that see the floor (grid samples)
    eval_floor: dict[str, np.ndarray]    # their GT floor coordinates (m)
    boxes: list[dict]
    room: dict
    frame: RasterFrame
    gt_raster: np.ndarray                # bool footprint raster
    cfg: dict
    known: np.ndarray | None = None      # bool, same frame: cells whose state is observable
    reference: dict | None = None        # masks-only oracle IoUs (for normalised scores)

    @classmethod
    def load(cls, scene_dir, cfg: dict) -> "GTContext":
        scene_dir = Path(scene_dir)
        rc = cfg["rewards"]
        homs = json.loads((scene_dir / "gt" / "floor_homographies.json").read_text())
        cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
        fp = json.loads((scene_dir / "gt" / "floorplan.json").read_text())
        K_rect = Pinhole.from_dict(homs["K_rect"])
        ids = sorted(homs["homographies"])
        gt_H = {k: np.array(v) for k, v in homs["homographies"].items()}
        fe = EquidistantFisheye.from_dict(cams[ids[0]]["intrinsics"])
        map_x, map_y, valid = rectify_maps(fe, K_rect)
        step = int(rc["grid_step"])
        grid = pixel_grid(K_rect.width, K_rect.height, step=step, offset=step / 2 - 0.5)
        gi = np.round(grid).astype(int)
        # nearest fisheye pixel for each rectified grid sample
        fx = np.rint(map_x[gi[:, 1], gi[:, 0]]).astype(int)
        fy = np.rint(map_y[gi[:, 1], gi[:, 0]]).astype(int)
        ok = valid[gi[:, 1], gi[:, 0]] & (fx >= 0) & (fy >= 0) & (fx < fe.width) & (fy < fe.height)
        eval_px, eval_fl = {}, {}
        for k in ids:
            mask = cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
            sel = ok.copy()
            sel[ok] = mask[fy[ok], fx[ok]] == LABEL_FLOOR
            eval_px[k] = grid[sel]
            eval_fl[k] = apply_homography(gt_H[k], grid[sel])
        frame = RasterFrame.for_room(fp["room"], rc["floorplan_resolution"], margin=1.0)
        gt_raster = rasterize_boxes(fp["boxes"], frame) > 0
        ctx = cls(scene_dir, ids, K_rect, gt_H, eval_px, eval_fl, fp["boxes"], fp["room"], frame, gt_raster, cfg)
        ctx.known = known_mask(scene_dir, frame, gt_raster)
        ctx.reference = floorplan_reference(ctx)
        return ctx


def known_mask(scene_dir, frame: RasterFrame, gt_raster: np.ndarray) -> np.ndarray:
    """Cells whose state is determinable: GT footprints, floor seen by >= 1 camera, and everything
    outside the room. Unknown = free floor inside the room that no camera can see."""
    counts, oframe = load_observability(scene_dir, res=frame.res)
    cells = frame.cell_centers().reshape(-1, 2)
    px = np.rint(oframe.world_to_px(cells)).astype(int)
    inside = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < oframe.width) & (px[:, 1] < oframe.height)
    known = np.ones(len(cells), bool)
    known[inside] = counts[px[inside, 1], px[inside, 0]] > 0
    known = known.reshape(frame.height, frame.width)
    return known | gt_raster


def floorplan_reference(ctx: "GTContext", method: str = "combined") -> dict:
    """IoUs of the masks-only oracle (GT poses, ``method``) - cached in gt/floorplan_reference.json."""
    path = ctx.scene_dir / "gt" / "floorplan_reference.json"
    if path.exists():
        ref = json.loads(path.read_text())
        if ref.get("method") == method and abs(ref.get("res", -1) - ctx.frame.res) < 1e-9:
            return ref
    from ..solvers.oracle import masks_only_boxes  # lazy: solvers import rewards indirectly
    from .rewards import raster_ious

    boxes = masks_only_boxes(ctx.scene_dir, method)
    raw, obs = raster_ious(boxes, ctx)
    ref = {"method": method, "res": ctx.frame.res, "raster_iou": raw, "observable_iou": obs,
           "boxes": boxes, "note": "masks-only oracle: GT poses + GT masks, solvers/floorplan_methods.py"}
    path.write_text(json.dumps(ref, indent=1))
    return ref
