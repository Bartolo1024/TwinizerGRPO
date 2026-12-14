"""Observable-floor map: which floor cells are seen as floor by at least one camera.

A footprint interior is never visible as floor, so a box edge can only be determined from masks
where the floor *just outside* it is observed. Free floor that no camera sees (typically behind
boxes next to walls) is indistinguishable from a footprint for any mask-based method.

The map is computed from GT poses + GT label masks (fisheye images, nearest pixel lookup) on the
room raster (``RasterFrame.for_room(room, res)``) and cached as ``gt/observable_floor.png``
(uint8 = number of views seeing floor at the cell, clipped to 255) + ``gt/observable_floor.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..geometry.cameras import EquidistantFisheye
from ..geometry.shapes import rect_corners
from .floorplan import RasterFrame, rasterize_boxes


def floor_view_counts(scene_dir, frame: RasterFrame, image_ids=None, erode: int = 1) -> np.ndarray:
    """(H, W) int: number of views whose ray to the cell centre lands on a floor pixel whose
    (2*erode+1)^2 neighbourhood is all floor (avoids counting cells next to a boundary in grazing
    views, where one pixel spans tens of cm of floor)."""
    scene_dir = Path(scene_dir)
    cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
    cells = frame.cell_centers().reshape(-1, 2)
    P = np.column_stack([cells, np.zeros(len(cells))])
    counts = np.zeros(len(cells), np.int32)
    for k in image_ids or sorted(cams):
        c = cams[k]
        fe = EquidistantFisheye.from_dict(c["intrinsics"])
        R, t = np.array(c["R_world_to_cam"]), np.array(c["t"])
        uv, ok = fe.project(P @ R.T + t)
        mask = cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
        floor = (mask == 0).astype(np.uint8)
        if erode > 0:
            floor = cv2.erode(floor, np.ones((2 * erode + 1,) * 2, np.uint8))
        ui = np.clip(np.rint(uv[:, 0]), 0, fe.width - 1).astype(int)
        vi = np.clip(np.rint(uv[:, 1]), 0, fe.height - 1).astype(int)
        counts += ok & (floor[vi, ui] > 0)
    return counts.reshape(frame.height, frame.width)


def compute_observability(scene_dir, res: float = 0.02, write: bool = True,
                          method: str = "exact") -> tuple[np.ndarray, RasterFrame]:
    """Number of views that observe each floor cell.

    method "mask":  views whose (eroded) GT mask shows floor at the cell - what a masks-based
                    method can resolve at the render resolution (conservative near boundaries).
    method "exact": geometric visibility by ray casting against the GT boxes (FOV respected),
                    evaluated only where the mask count is 0 (the mask count never reports a cell
                    that is geometrically hidden - validated by scripts/validate_observability.py).
    """
    scene_dir = Path(scene_dir)
    fp = json.loads((scene_dir / "gt" / "floorplan.json").read_text())
    frame = RasterFrame.for_room(fp["room"], res)
    counts = floor_view_counts(scene_dir, frame)
    if method == "exact":
        spec = json.loads((scene_dir / "scene_spec.json").read_text())
        cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
        foot = rasterize_boxes(fp["boxes"], frame) > 0
        todo = np.flatnonzero(((counts == 0) & ~foot).ravel())
        if len(todo):
            cells = frame.cell_centers().reshape(-1, 2)[todo]
            flat = counts.ravel().copy()
            flat[todo] = exact_visibility(cells, cams, spec)
            counts = flat.reshape(counts.shape)
    if write:
        cv2.imwrite(str(scene_dir / "gt" / "observable_floor.png"), np.minimum(counts, 255).astype(np.uint8))
        (scene_dir / "gt" / "observable_floor.json").write_text(json.dumps({
            "frame": frame.to_dict(), "method": method,
            "source": "GT poses + GT masks (fisheye, nearest pixel, floor eroded 1 px)"
                      + ("; cells with no mask observation re-checked by exact ray casting" if method == "exact" else ""),
            "value": "number of views that observe floor at the cell centre (clipped to 255)"}, indent=1))
    return counts, frame


def load_observability(scene_dir, res: float = 0.02, method: str = "exact") -> tuple[np.ndarray, RasterFrame]:
    """Cached map if present at this resolution, else computed (and cached)."""
    scene_dir = Path(scene_dir)
    js = scene_dir / "gt" / "observable_floor.json"
    if js.exists():
        info = json.loads(js.read_text())
        meta = info["frame"]
        if abs(meta["res"] - res) < 1e-9 and info.get("method") == method:
            img = cv2.imread(str(scene_dir / "gt" / "observable_floor.png"), cv2.IMREAD_UNCHANGED)
            return img.astype(np.int32), RasterFrame(meta["x0"], meta["y0"], meta["x1"], meta["y1"], meta["res"])
    return compute_observability(scene_dir, res, write=True, method=method)


def observability_classes(counts: np.ndarray, frame: RasterFrame, gt_boxes: list[dict]) -> np.ndarray:
    """uint8 classes on ``frame``: 0 = unobserved free floor (UNKNOWN), 1 = observed free floor,
    2 = GT footprint."""
    foot = rasterize_boxes(gt_boxes, frame) > 0
    cls = np.where(counts > 0, 1, 0).astype(np.uint8)
    cls[foot] = 2
    return cls


def footprint_edge_observability(counts: np.ndarray, frame: RasterFrame, gt_boxes: list[dict],
                                 ring: float = 0.06) -> list[dict]:
    """Per GT box: fraction of a ``ring``-wide band just outside the footprint (inside the room)
    that is observed floor, and the unobserved free area within 0.5 m of the footprint."""
    foot_all = rasterize_boxes(gt_boxes, frame) > 0
    out = []
    r_px = max(1, int(round(ring / frame.res)))
    near_px = int(round(0.5 / frame.res))
    for b in gt_boxes:
        f = rasterize_boxes([b], frame) > 0
        band = cv2.dilate(f.astype(np.uint8), np.ones((2 * r_px + 1,) * 2, np.uint8)).astype(bool) & ~foot_all
        near = cv2.dilate(f.astype(np.uint8), np.ones((2 * near_px + 1,) * 2, np.uint8)).astype(bool) & ~foot_all
        out.append({"id": b.get("id"), "area_m2": float(f.sum() * frame.res ** 2),
                    "edge_observed_frac": float((counts[band] > 0).mean()) if band.any() else float("nan"),
                    "unobserved_free_within_0.5m_m2": float(((counts == 0) & near).sum() * frame.res ** 2)})
    return out


def exact_visibility(cells_xy: np.ndarray, cams: dict, spec: dict, image_ids=None) -> np.ndarray:
    """Ray-casting check (validation only): number of cameras with an unoccluded line of sight to
    each floor cell (boxes as oriented prisms, walls as the room boundary, fisheye FOV respected)."""
    boxes = spec["boxes"]
    P = np.column_stack([cells_xy, np.zeros(len(cells_xy))])
    counts = np.zeros(len(P), np.int32)
    for k in image_ids or sorted(cams):
        c = cams[k]
        fe = EquidistantFisheye.from_dict(c["intrinsics"])
        R, t = np.array(c["R_world_to_cam"]), np.array(c["t"])
        _, ok = fe.project(P @ R.T + t)
        C = np.array(c["center"])
        d = P - C  # segment C -> P, parameter s in [0, 1)
        vis = ok.copy()
        for b in boxes:
            cy, sy = np.cos(b["yaw"]), np.sin(b["yaw"])
            o = C - np.array([b["center"][0], b["center"][1], 0.0])
            # box-local coordinates
            ol = np.array([o[0] * cy + o[1] * sy, -o[0] * sy + o[1] * cy, o[2]])
            dl = np.stack([d[:, 0] * cy + d[:, 1] * sy, -d[:, 0] * sy + d[:, 1] * cy, d[:, 2]], 1)
            half = np.array([b["size"][0] / 2, b["size"][1] / 2])
            lo = np.array([-half[0], -half[1], 0.0])
            hi = np.array([half[0], half[1], b["size"][2]])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - ol) / dl
                t2 = (hi - ol) / dl
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            # hit strictly before reaching the floor point (s < 1 - eps); grazing the base at s=1 is not occlusion
            vis &= ~((tmax >= tmin) & (tmax > 0) & (tmin < 1 - 1e-6))
        counts += vis
    return counts


def footprint_corners(b):  # convenience for plots
    return rect_corners(b["center"], b["size"][:2], b["yaw"])
