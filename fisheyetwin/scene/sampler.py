"""Procedural scene sampling (pure Python). Output: a JSON-serialisable scene spec.

Everything is derived from ``numpy.random.default_rng(SeedSequence(seed))`` so a scene is fully
determined by (config, seed).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, box as shapely_box
from shapely.ops import unary_union

from ..geometry.conventions import (cv_extrinsics_to_blender_matrix, rotation_look_at,
                                    rotation_matrix_axis_angle)
from ..geometry.shapes import rect_corners, rect_polygon

SPEC_VERSION = 1

# label ids in masks
LABEL_FLOOR = 0
LABEL_WALL = 1
LABEL_BOX0 = 2
LABEL_INVALID = 65535  # outside the fisheye image circle


def image_id(cam: int, frame: int) -> str:
    return f"cam_{cam:03d}_f{frame:02d}"


def _uniform(rng, rng_pair):
    lo, hi = rng_pair
    return float(rng.uniform(lo, hi))


def sample_boxes(rng, cfg_scene, W, L):
    n_target = int(rng.integers(cfg_scene["n_boxes"][0], cfg_scene["n_boxes"][1] + 1))
    gap, margin = cfg_scene["min_gap"], cfg_scene["wall_margin"]
    inner = shapely_box(margin, margin, W - margin, L - margin)
    boxes, polys = [], []
    attempts = 0
    while len(boxes) < n_target and attempts < 5000:
        attempts += 1
        w = _uniform(rng, cfg_scene["box_size"]["w"])
        l = _uniform(rng, cfg_scene["box_size"]["l"])
        h = _uniform(rng, cfg_scene["box_size"]["h"])
        rotated = rng.uniform() < cfg_scene["yaw_rotated_fraction"]
        yaw = float(rng.uniform(-np.pi / 2, np.pi / 2)) if rotated else float(rng.choice([0.0, np.pi / 2]))
        c = [float(rng.uniform(0, W)), float(rng.uniform(0, L))]
        poly = rect_polygon(c, (w, l), yaw)
        if not inner.contains(poly):
            continue
        if any(poly.distance(p) < gap for p in polys):
            continue
        polys.append(poly)
        boxes.append({
            "id": len(boxes),
            "label": LABEL_BOX0 + len(boxes),
            "center": c,
            "size": [w, l, h],
            "yaw": yaw,
            "material": {"kind": str(rng.choice(["cardboard", "plastic", "metal", "wood"])),
                         "color": [float(x) for x in rng.uniform(0.15, 0.85, 3)],
                         "seed": float(rng.uniform(0, 1000))},
        })
    return boxes


def sample_markers(rng, cfg_m, W, L, boxes):
    if not cfg_m.get("enabled", False):
        return []
    size = cfg_m["size"]
    total = size * 8.0 / 6.0  # white quiet zone of one cell on each side
    obstacles = unary_union([rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in boxes]) if boxes else None
    sp = cfg_m["spacing"]
    markers = []
    nx, ny = max(1, int(W // sp)), max(1, int(L // sp))
    cells = [(i, j) for i in range(nx) for j in range(ny)]
    for (i, j) in cells:
        for _try in range(10):
            c = [float((i + rng.uniform(0.2, 0.8)) * W / nx), float((j + rng.uniform(0.2, 0.8)) * L / ny)]
            yaw = float(rng.uniform(-np.pi, np.pi))
            poly = rect_polygon(c, (total, total), yaw)
            if not shapely_box(0.3, 0.3, W - 0.3, L - 0.3).contains(poly):
                continue
            if obstacles is not None and poly.distance(obstacles) < 0.1:
                continue
            mid = len(markers)
            markers.append({
                "id": mid,
                "center": c,
                "size": size,
                "total_size": total,
                "yaw": yaw,
                # corners of the black square in ArUco order: TL, TR, BR, BL of the marker image,
                # with image-up = local +y, image-right = local +x
                "corners_world": rect_corners(c, (size, size), yaw)[[3, 2, 1, 0]].tolist(),
            })
            break
    return markers


def sample_cameras(rng, cfg_cam, W, L, wall_height, boxes):
    n = int(cfg_cam["n_cameras"])
    nf = int(cfg_cam["frames_per_camera"])
    clearance = cfg_cam["clearance"]
    fov = np.deg2rad(cfg_cam["fisheye_fov_deg"])
    nx = max(1, int(round(np.sqrt(n * W / L))))
    ny = int(np.ceil(n / nx))
    cells = [(i, j) for j in range(ny) for i in range(nx)]
    order = rng.permutation(len(cells))[:n]
    cells = [cells[k] for k in sorted(order)]
    inset = 1.0
    box_geoms = [(rect_polygon(b["center"], b["size"][:2], b["yaw"]), b["size"][2]) for b in boxes]

    def ok(C):
        if not (clearance <= C[0] <= W - clearance and clearance <= C[1] <= L - clearance):
            return False
        if C[2] > wall_height - clearance:
            return False
        for poly, h in box_geoms:
            if C[2] < h + clearance and poly.distance(Point(C[0], C[1])) < clearance:
                return False
        return True

    cams = []
    for ci, (i, j) in enumerate(cells):
        for _try in range(100):
            x = inset + (i + 0.5 + rng.uniform(-0.25, 0.25)) * (W - 2 * inset) / nx
            y = inset + (j + 0.5 + rng.uniform(-0.25, 0.25)) * (L - 2 * inset) / ny
            z = _uniform(rng, cfg_cam["height"])
            C0 = np.array([x, y, z])
            if ok(C0):
                break
        tilt = np.deg2rad(rng.uniform(0, cfg_cam["tilt_max_deg"]))
        az = rng.uniform(0, 2 * np.pi)
        fwd = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
        yaw = rng.uniform(0, 2 * np.pi)
        R0 = rotation_look_at(fwd, up_hint=(np.cos(yaw), np.sin(yaw), 0.0))
        frames = []
        for f in range(nf):
            for _try in range(100):
                C = C0 + rng.normal(0, cfg_cam["jitter"]["position"], 3)
                axis = rng.normal(size=3)
                ang = np.deg2rad(rng.normal(0, cfg_cam["jitter"]["rotation_deg"]))
                # rotate the camera body: R_w2c' = R_w2c @ dR^T  (dR in world frame)
                dR = rotation_matrix_axis_angle(axis, ang)
                R = R0 @ dR.T
                if ok(C):
                    break
            t = -R @ C
            frames.append({
                "image_id": image_id(ci, f),
                "camera": ci,
                "frame": f,
                "R_world_to_cam": R.tolist(),
                "t": t.tolist(),
                "center": C.tolist(),
                "blender_matrix_world": cv_extrinsics_to_blender_matrix(R, t).tolist(),
            })
        cams.append({"camera": ci, "nominal_center": C0.tolist(), "tilt_deg": float(np.rad2deg(tilt)),
                     "fov": fov, "frames": frames})
    return cams


def sample_lights(W, L, wall_height, spacing=5.0, power=900.0, color=(1.0, 1.0, 1.0)):
    nx, ny = max(1, int(round(W / spacing))), max(1, int(round(L / spacing)))
    lights = []
    for i in range(nx):
        for j in range(ny):
            lights.append({"type": "AREA", "location": [(i + 0.5) * W / nx, (j + 0.5) * L / ny, wall_height - 0.05],
                           "size": 1.5, "power": float(power), "color": [float(c) for c in color]})
    return lights


def sample_scene(cfg: dict, seed: int) -> dict:
    ss = np.random.SeedSequence(seed)
    rng_room, rng_box, rng_mark, rng_cam, rng_tex = [np.random.default_rng(s) for s in ss.spawn(5)]
    cs = cfg["scene"]
    W = _uniform(rng_room, cs["room"]["width"])
    L = _uniform(rng_room, cs["room"]["length"])
    Hw = float(cs["room"]["wall_height"])
    boxes = sample_boxes(rng_box, cs, W, L)
    markers = sample_markers(rng_mark, cs["markers"], W, L, boxes)
    cameras = sample_cameras(rng_cam, cfg["cameras"], W, L, Hw, boxes)
    images = [fr for c in cameras for fr in c["frames"]]
    return {
        "spec_version": SPEC_VERSION,
        "seed": int(seed),
        "room": {"width": W, "length": L, "wall_height": Hw, "origin": "corner",
                 "extent_xy": [[0.0, 0.0], [W, L]]},
        "floor_texture_id": (int(rng_tex.integers(0, cs["n_floor_textures"])) if not cs.get("floor_texture_ids")
                             else int(rng_tex.choice(cs["floor_texture_ids"]))),
        "texture_seed": float(rng_tex.uniform(0, 1000)),
        "labels": {"floor": LABEL_FLOOR, "wall": LABEL_WALL, "box0": LABEL_BOX0, "invalid": LABEL_INVALID},
        "boxes": boxes,
        "markers": markers,
        "marker_dictionary": cs["markers"].get("dictionary", "DICT_4X4_100"),
        "lights": sample_lights(W, L, Hw, spacing=float(cs.get("light_spacing", 5.0)),
                                power=cs.get("light_power", 250.0), color=cs.get("light_color", (1.0, 1.0, 1.0))),
        "cameras": cameras,
        "images": images,
        "render": {"width": int(cfg["render"]["width"]), "height": int(cfg["render"]["height"]),
                   "fisheye_fov": float(np.deg2rad(cfg["cameras"]["fisheye_fov_deg"]))},
    }
