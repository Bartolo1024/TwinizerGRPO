"""`fisheyetwin export-blend`: solution + GT -> review .blend (Blender run via subprocess)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point
from shapely.ops import unary_union

from ..geometry.cameras import Pinhole
from ..geometry.conventions import cv_extrinsics_to_blender_matrix
from ..geometry.homography import pose_from_floor_homography
from ..geometry.shapes import rect_polygon
from ..gt.floorplan import RasterFrame
from ..render.blender import run_blender
from .floorplan_image import floorplan_rgba, overlay_image

README_TEXT = """FisheyeTwin review file
=======================
Collections (Outliner, top right; click the eye / checkbox icons to toggle):
  GT              - ground-truth scene: floor, walls, ceiling (hidden in the viewport by default so you
                    can look from above), boxes, the {n_cams} fisheye cameras and lights.
  Reconstruction  - predicted boxes (semi-transparent orange, extruded to their estimated height or
                    {default_h} m) and predicted camera frustums (pinhole, K_rect field of view)
                    recovered from the predicted homographies.
  Errors          - tubes from each GT box centre to its matched predicted box centre, coloured
                    green (0 m) -> red (>= {err_max} m centre error); red pins = missed GT boxes,
                    magenta pins = unmatched predictions.
  FloorplanOverlays - top-down floor-plan images lying on the floor: GT (green), prediction (red),
                    and a combined overlay (green = GT only, red = prediction only, yellow = both).
Navigation:
  * Viewport shading: press Z -> Material Preview to see textures and transparency.
  * Walk / fly: View > Navigation > Walk Navigation (Shift+` on US keyboards). WASD to move, mouse to
    look, Tab toggles gravity (walk vs fly), E/Q up/down, Shift = faster, LMB to confirm, RMB to cancel.
  * The camera "WalkCam" stands at eye height (1.7 m). Numpad 0 looks through it; with the camera
    view active, Walk Navigation moves the camera itself.
  * Toggle the ceiling: Outliner > GT > Scene > Ceiling (monitor/eye icon).
Metrics of this solution: {metrics}
"""


def _match(gt, pred):
    gp = [rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in gt]
    pp = [rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in pred]
    M = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gp):
        for j, p in enumerate(pp):
            if g.intersects(p):
                a = g.intersection(p).area
                M[i, j] = a / (g.area + p.area - a)
    if not M.size:
        return []
    r, c = linear_sum_assignment(-M)
    return [(i, j) for i, j in zip(r, c) if M[i, j] > 0.05]


def _walk_position(gt_boxes, room):
    W, L = room["width"], room["length"]
    obst = unary_union([rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in gt_boxes]) if gt_boxes else None
    best, best_d = (W / 2, L / 2), -1
    for x in np.linspace(1.0, W - 1.0, 25):
        for y in np.linspace(1.0, L - 1.0, 25):
            d = obst.distance(Point(x, y)) if obst is not None else 10.0
            d = min(d, 1.5) - 0.02 * np.hypot(x - W / 2, y - L / 2)  # prefer central and free
            if d > best_d:
                best, best_d = (x, y), d
    return best


def _color(err, err_max):
    a = float(np.clip(err / err_max, 0, 1))
    return [a, 1 - a, 0.0]


def export_blend(scene_dir, solution: dict, out_path, cfg: dict, metrics: dict | None = None,
                 default_height: float = 1.0, err_max: float = 0.5, log=print) -> Path:
    scene_dir = Path(scene_dir).resolve()
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / (out_path.stem + "_assets")
    work.mkdir(exist_ok=True)
    gt = json.loads((scene_dir / "gt" / "floorplan.json").read_text())
    homs = json.loads((scene_dir / "gt" / "floor_homographies.json").read_text())
    K_rect = Pinhole.from_dict(homs["K_rect"])
    room = gt["room"]
    pred = (solution.get("floorplan") or {}).get("boxes", [])

    # floor-plan images (same raster frame for all three)
    frame = RasterFrame.for_room(room, 0.02)
    cv2.imwrite(str(work / "floorplan_gt.png"), floorplan_rgba(gt["boxes"], frame, (0, 200, 0)))
    cv2.imwrite(str(work / "floorplan_pred.png"), floorplan_rgba(pred, frame, (0, 0, 220)))
    ov = overlay_image(gt["boxes"], pred, frame)
    cv2.imwrite(str(work / "floorplan_overlay.png"), np.dstack([ov, np.full(ov.shape[:2], 230, np.uint8)]))
    plane = {"center": [(frame.x0 + frame.x1) / 2, (frame.y0 + frame.y1) / 2],
             "size": [frame.width * frame.res, frame.height * frame.res]}

    matches = _match(gt["boxes"], pred)
    errors = []
    for i, j in matches:
        g, p = gt["boxes"][i], pred[j]
        e = float(np.linalg.norm(np.subtract(g["center"], p["center"])))
        errors.append({"from": g["center"], "to": p["center"], "err": e, "color": _color(e, err_max)})
    mg = {i for i, _ in matches}
    mp = {j for _, j in matches}
    missed = [gt["boxes"][i]["center"] for i in range(len(gt["boxes"])) if i not in mg]
    spurious = [pred[j]["center"] for j in range(len(pred)) if j not in mp]

    pred_cams = []
    for k, H in sorted((solution.get("homographies") or {}).items()):
        try:
            R, t = pose_from_floor_homography(np.array(H, float), K_rect.K)
        except np.linalg.LinAlgError:
            continue
        M = cv_extrinsics_to_blender_matrix(R, t)
        if np.all(np.isfinite(M)) and np.abs(M[:3, 3]).max() < 1e3:
            pred_cams.append({"name": f"pred_{k}", "matrix_world": M.tolist()})

    walk_xy = _walk_position(gt["boxes"], room)
    readme = README_TEXT.format(n_cams=len(homs["homographies"]), default_h=default_height, err_max=err_max,
                                metrics=json.dumps(metrics or {}, indent=1))
    (out_path.parent / (out_path.stem + "_README.md")).write_text(readme)
    job = {
        "out": str(out_path),
        "pred_boxes": [{"center": b["center"], "size": b["size"][:2], "yaw": b["yaw"],
                        "height": float(b.get("height", default_height))} for b in pred],
        "errors": errors, "missed": missed, "spurious": spurious,
        "pred_cameras": pred_cams, "rect_hfov": float(2 * np.arctan((K_rect.width / 2) / K_rect.fx)),
        "floorplans": [{"name": "Floorplan_GT", "image": str(work / "floorplan_gt.png"), "z": 0.004},
                       {"name": "Floorplan_Pred", "image": str(work / "floorplan_pred.png"), "z": 0.006},
                       {"name": "Floorplan_Overlay", "image": str(work / "floorplan_overlay.png"), "z": 0.008,
                        "hidden": True}],
        "floorplan_plane": plane,
        "walk_camera": {"location": [walk_xy[0], walk_xy[1], 1.7],
                        "look_at": [room["width"] / 2 if walk_xy[0] < room["width"] / 2 else 0.0, walk_xy[1], 1.7]},
        "readme": readme,
    }
    job_path = work / "export_job.json"
    job_path.write_text(json.dumps(job, indent=1))
    _, dt = run_blender("export_review.py", [job_path], exe=cfg["render"].get("blender", "blender"),
                        blend_file=scene_dir / "scene.blend", log_path=work / "blender_export.log")
    log(f"[export-blend] wrote {out_path} in {dt:.1f}s ({len(pred)} predicted boxes, {len(pred_cams)} predicted cameras, "
        f"{len(errors)} matches)")
    return out_path
