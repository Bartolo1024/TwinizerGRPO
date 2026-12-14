"""Floor-plan methods from label masks + camera poses (shared by diagnostics, oracle and baseline).

methods
  "carving"   multi-view floor carving (Phase 1 default): a cell is free if enough views see floor
              there, unknown/occupied otherwise; components -> robust rectangles.
  "majority"  naive mask projection: occupied if at least as many views see box as floor at the
              cell (box pixels projected through the floor plane; suffers from height parallax).
  "contact"   contact-edge projection: only box/floor *contact* edges (base of box faces) are
              projected to the floor; clustered; rectangle per cluster.
  "combined"  carving rectangles whose sides are snapped to supporting contact points.
"""

from __future__ import annotations

import numpy as np

from .floorplan_fit import (boxes_from_contacts, carve_floorplan, combine_carving_contacts, contact_points,
                            fisheye_view, floor_hits)
from .oracle import semantic_labels

METHODS = ("carving", "majority", "contact", "combined")


def build_views(fisheyes: dict, poses: dict, masks: dict, erode_floor: int = 1):
    """fisheyes/poses/masks keyed by image id; masks are instance label masks (GT format)."""
    views, raw = [], []
    for k in sorted(poses):
        R, t = poses[k]
        m = masks[k]
        views.append(fisheye_view(fisheyes[k], R, t, semantic_labels(m, erode_floor=erode_floor)))
        raw.append((k, semantic_labels(m, erode_floor=0)))
    return views, raw


def floor_bounds(fisheyes, poses, raw_labels, step: int = 8, max_range: float = 40.0):
    """Grid bounds from the floor points of all floor-labelled pixels (robust percentiles)."""
    pts = []
    for k, lab in raw_labels:
        v, u = np.nonzero(lab[::step, ::step] == 0)
        X, ok = floor_hits(fisheyes[k], *poses[k], np.stack([u * step, v * step], 1).astype(float))
        C = -poses[k][0].T @ poses[k][1]
        ok &= np.linalg.norm(X - C[:2], axis=1) < max_range
        pts.append(X[ok])
    P = np.concatenate(pts)
    lo = np.percentile(P, 0.5, axis=0) - 0.5
    hi = np.percentile(P, 99.5, axis=0) + 0.5
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def all_contact_points(fisheyes, poses, raw_labels, max_step=0.04, min_cos=0.5):
    pts = [contact_points(fisheyes[k], *poses[k], lab, max_step=max_step, min_cos=min_cos)
           for k, lab in raw_labels]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def run_methods(fisheyes: dict, poses: dict, masks: dict, methods=METHODS, carve_kw: dict | None = None,
                bounds=None, force_free=None, contact_kw: dict | None = None) -> dict:
    carve_kw = dict(carve_kw or {})
    carve_kw.setdefault("res", 0.02)
    views, raw = build_views(fisheyes, poses, masks, erode_floor=carve_kw.pop("erode_floor", 1))
    if bounds is None:
        bounds = floor_bounds(fisheyes, poses, raw)
    out = {"_bounds": bounds}
    carved = None
    if "carving" in methods or "combined" in methods:
        carved = carve_floorplan(views, bounds=bounds, force_free=force_free, **carve_kw)
        out["carving"] = carved
    if "majority" in methods:
        out["majority"] = carve_floorplan(views, bounds=bounds, rule="majority", **carve_kw)
    if "contact" in methods or "combined" in methods:
        pts = all_contact_points(fisheyes, poses, raw, **(contact_kw or {}))
        out["_contact_points"] = pts
        if "contact" in methods:
            out["contact"] = boxes_from_contacts(pts)
        if "combined" in methods:
            out["combined"] = combine_carving_contacts(carved, pts)
    return out
