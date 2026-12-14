"""Phase 2, milestones 2-4: observability, contact edges, combined method, reward variants."""

import copy
import json

import cv2
import numpy as np
import pytest

from fisheyetwin.gt.floorplan import RasterFrame, rasterize_boxes
from fisheyetwin.gt.observability import compute_observability, exact_visibility, load_observability
from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import floorplan_reward
from fisheyetwin.solvers.floorplan_fit import rect_from_contacts
from fisheyetwin.solvers.oracle import masks_only_boxes

pytestmark = pytest.mark.blender


def test_rect_from_contacts_unbiased():
    """Noisy perimeter points -> side medians recover the rectangle (no outward bias)."""
    rng = np.random.default_rng(0)
    w, l, yaw, c = 1.6, 0.9, 0.3, np.array([2.0, 3.0])
    a = np.r_[rng.uniform(-w / 2, w / 2, 400), rng.uniform(-w / 2, w / 2, 400), np.full(300, -w / 2), np.full(300, w / 2)]
    b = np.r_[np.full(400, -l / 2), np.full(400, l / 2), rng.uniform(-l / 2, l / 2, 300), rng.uniform(-l / 2, l / 2, 300)]
    P = np.stack([a, b], 1) + rng.normal(0, 0.01, (1400, 2))
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    r = rect_from_contacts(P @ R.T + c, yaw=yaw)
    assert abs(r["size"][0] - w) < 0.005 and abs(r["size"][1] - l) < 0.005
    assert np.linalg.norm(np.array(r["center"]) - c) < 0.005


def test_observability_mask_map_never_overclaims(small_scene):
    counts, fr = compute_observability(small_scene, method="mask", write=False)
    spec = json.loads((small_scene / "scene_spec.json").read_text())
    cams = json.loads((small_scene / "gt" / "cameras.json").read_text())["images"]
    fp = json.loads((small_scene / "gt" / "floorplan.json").read_text())
    foot = rasterize_boxes(fp["boxes"], fr) > 0
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero((counts.ravel() > 0) & ~foot.ravel()), 400, replace=False)
    ex = exact_visibility(fr.cell_centers().reshape(-1, 2)[idx], cams, spec)
    assert (ex > 0).all()  # every mask-observed free cell is geometrically visible


def test_masks_only_oracle_quality(small_scene, small_cfg):
    ctx = GTContext.load(small_scene, small_cfg)
    _, m = floorplan_reward({"boxes": masks_only_boxes(small_scene, "combined")}, ctx)
    _, mc = floorplan_reward({"boxes": masks_only_boxes(small_scene, "carving")}, ctx)
    print("masks-only oracle combined", m["raster_iou"], "carving", mc["raster_iou"])
    assert m["raster_iou"] > 0.85
    assert m["raster_iou"] >= mc["raster_iou"] - 0.01


def test_reward_variants_and_degenerates(small_scene, small_cfg):
    ctx = GTContext.load(small_scene, small_cfg)
    assert ctx.known is not None and ctx.reference["raster_iou"] > 0
    W, L = ctx.room["width"], ctx.room["length"]
    unk = (~ctx.known).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(unk)
    hide = []
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        c = ctx.frame.px_to_world(np.array([[x + (w - 1) / 2, y + (h - 1) / 2]]))[0]
        hide.append({"center": c.tolist(), "size": [w * ctx.frame.res, h * ctx.frame.res], "yaw": 0.0})
    degenerate = {"empty": [], "giant": [{"center": [W / 2, L / 2], "size": [W, L], "yaw": 0.0}],
                  "grid": [{"center": [x, y], "size": [1.0, 1.0], "yaw": 0.0}
                           for x in np.arange(1, W, 2.0) for y in np.arange(1, L, 2.0)],
                  "unobservable_only": hide}
    for var in ("raw", "observable", "normalized"):
        cfg = copy.deepcopy(small_cfg)
        cfg["rewards"]["floorplan_iou_variant"] = var
        ctx.cfg = cfg
        r_ref, m = floorplan_reward({"boxes": ctx.reference["boxes"]}, ctx)
        for k in ("raster_iou", "observable_iou", "normalized_iou", "normalized_observable_iou"):
            assert k in m
        assert m["iou_variant"] == var
        assert r_ref > 0.8, (var, r_ref)
        for name, boxes in degenerate.items():
            r, _ = floorplan_reward({"boxes": boxes}, ctx)
            assert r < 0.2, (var, name, r)
