"""Milestone 2/3 diagnostics: why does masks-only floor-plan reconstruction lose IoU with GT poses?

Usage: python scripts/diagnose_floorplan.py data/scene_0000 [--flat data/diag/scene_0000_flat]
                                            [--poses gt|l0] [--out results/diag]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fisheyetwin.cli import _cfg_for_scene
from fisheyetwin.geometry.cameras import EquidistantFisheye
from fisheyetwin.geometry.homography import pose_from_floor_homography
from fisheyetwin.gt.floorplan import RasterFrame, rasterize_boxes
from fisheyetwin.gt.observability import (footprint_edge_observability, load_observability,
                                          observability_classes)
from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import floorplan_reward
from fisheyetwin.solvers.floorplan_methods import run_methods


def load_inputs(scene, poses="gt", cfg=None):
    scene = Path(scene)
    cams = json.loads((scene / "gt" / "cameras.json").read_text())["images"]
    fe = {k: EquidistantFisheye.from_dict(c["intrinsics"]) for k, c in cams.items()}
    masks = {k: cv2.imread(str(scene / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED) for k in cams}
    if poses == "gt":
        P = {k: (np.array(c["R_world_to_cam"]), np.array(c["t"])) for k, c in cams.items()}
    else:  # level-0 baseline poses
        from fisheyetwin.solvers.baseline import BaselineSolver
        from fisheyetwin.tasks.inputs import TaskInputs
        b = BaselineSolver(cfg, level=0)
        inp = TaskInputs.load(scene, 0)
        P, _ = b.poses_level0(inp)
    return fe, P, masks


def iou_known(pred_boxes, gt_boxes, cls, frame):
    """IoU restricted to cells whose state is observable (cls != 0)."""
    p = rasterize_boxes(pred_boxes, frame) > 0
    g = cls == 2
    known = cls != 0
    inter = (p & g & known).sum()
    union = ((p | g) & known).sum()
    return float(inter / union) if union else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--flat", default=None)
    ap.add_argument("--poses", default="gt", choices=["gt", "l0"])
    ap.add_argument("--out", default="results/diag")
    a = ap.parse_args()
    scene = Path(a.scene)
    cfg = _cfg_for_scene(scene, None, [])
    ctx = GTContext.load(scene, cfg)
    counts, frame = load_observability(scene)
    fp = json.loads((scene / "gt" / "floorplan.json").read_text())
    cls = observability_classes(counts, frame, fp["boxes"])
    fe, poses, masks = load_inputs(scene, a.poses, cfg)

    rows = {}

    def score(name, boxes):
        r, m = floorplan_reward({"boxes": boxes}, ctx)
        rows[name] = {"raster_iou": m["raster_iou"], "iou_known": iou_known(boxes, fp["boxes"], cls, frame),
                      "f1@0.5": m["f1@0.5"], "center_err_cm": 100 * m["center_err_m"],
                      "size_err_cm": 100 * m["size_err_m"], "yaw_err_deg": m["yaw_err_deg"], "n_pred": m["n_pred"]}
        print(f"{name:34s} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[name].items()),
              flush=True)

    carve_kw = None
    if a.poses == "l0":  # noisy poses: the baseline's tolerant carving settings
        bc = cfg["baseline"]
        carve_kw = {"res": float(bc.get("grid_resolution", 0.04)), "free_min_votes": int(bc.get("free_min_votes", 2)),
                    "free_ratio": float(bc.get("free_ratio", 0.15)), "wall_min_votes": int(bc.get("wall_min_votes", 2))}
    res = run_methods(fe, poses, masks, carve_kw=carve_kw)
    for m in ("carving", "majority", "contact", "combined"):
        score(m, res[m])

    # (a) observability oracle: GT-unobservable free cells forced free
    unknown = cls == 0

    def force_free(cells):
        px = np.rint(frame.world_to_px(cells)).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < frame.width) & (px[:, 1] < frame.height)
        out = np.zeros(len(cells), bool)
        out[ok] = unknown[px[ok, 1], px[ok, 0]]
        return out

    res_a = run_methods(fe, poses, masks, methods=("carving", "combined"), force_free=force_free, carve_kw=carve_kw)
    score("carving + unobservable->free", res_a["carving"])
    score("combined + unobservable->free", res_a["combined"])

    if a.flat:
        ctx_f = GTContext.load(a.flat, cfg)
        fe_f, poses_f, masks_f = load_inputs(a.flat, "gt")
        res_f = run_methods(fe_f, poses_f, masks_f, methods=("carving", "majority", "contact", "combined"))
        for m in ("carving", "majority", "contact", "combined"):
            r, mm = floorplan_reward({"boxes": res_f[m]}, ctx_f)
            rows[f"flat: {m}"] = {"raster_iou": mm["raster_iou"], "f1@0.5": mm["f1@0.5"],
                                  "center_err_cm": 100 * mm["center_err_m"], "size_err_cm": 100 * mm["size_err_m"],
                                  "yaw_err_deg": mm["yaw_err_deg"], "n_pred": mm["n_pred"]}
            print(f"flat: {m:28s} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                               for k, v in rows[f'flat: {m}'].items()), flush=True)

    # observability statistics
    edge = footprint_edge_observability(counts, frame, fp["boxes"])
    room_free = cls != 2
    stats = {
        "unobserved_free_fraction_of_room": float((cls == 0).mean()),
        "unobserved_free_area_m2": float((cls == 0).sum() * frame.res ** 2),
        "footprint_area_m2": float((cls == 2).sum() * frame.res ** 2),
        "unobserved_fraction_of_free_floor": float((cls == 0).sum() / room_free.sum()),
        "edge_observed_frac_mean": float(np.nanmean([e["edge_observed_frac"] for e in edge])),
        "edge_observed_frac_min": float(np.nanmin([e["edge_observed_frac"] for e in edge])),
        "boxes_with_edge_obs_below_0.9": int(sum(e["edge_observed_frac"] < 0.9 for e in edge)),
        "per_box": edge,
    }
    print(json.dumps({k: v for k, v in stats.items() if k != "per_box"}, indent=1))

    # per-box parallax check for the naive method: centre shift vs box height
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{scene.name}_{a.poses}"
    (out / f"{tag}.json").write_text(json.dumps({"rows": rows, "observability": stats}, indent=1))
    vis = np.zeros(cls.shape + (3,), np.uint8)
    vis[cls == 1] = (90, 90, 90)
    vis[cls == 2] = (0, 160, 0)
    vis[cls == 0] = (0, 0, 255)
    cv2.imwrite(str(out / f"{scene.name}_observability.png"), vis)


if __name__ == "__main__":
    main()
