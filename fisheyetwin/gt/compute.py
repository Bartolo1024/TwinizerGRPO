"""Ground-truth computation from a scene spec (+ the Blender label/depth renders)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..exr import read_depth
from ..geometry.cameras import EquidistantFisheye, Pinhole
from ..geometry.conventions import world_to_cam
from ..geometry.homography import apply_homography, image_to_floor_homography
from ..geometry.rectify import rectify_image
from ..geometry.shapes import rect_corners
from ..scene.sampler import LABEL_INVALID
from .floorplan import RasterFrame, rasterize_boxes

CONVENTION_TEXT = ("OpenCV camera frame (x right, y down, z forward); X_cam = R_world_to_cam @ X_world + t; "
                   "world Z up, floor Z=0, metres; pixel centres at integer coordinates, (0,0) = top-left pixel centre")
HOMOGRAPHY_TEXT = ("H maps homogeneous pixels (u, v, 1) of the rectified pinhole image (intrinsics K_rect, same pose "
                   "as the fisheye camera) to homogeneous floor coordinates (X, Y, 1) in world metres on Z=0. "
                   "H = inv(K_rect @ [r1 r2 t]); stored with unit Frobenius norm, sign such that the principal "
                   "point has w > 0. Defined up to scale.")


def fisheye_from_spec(spec: dict) -> EquidistantFisheye:
    r = spec["render"]
    return EquidistantFisheye.from_blender(r["fisheye_fov"], r["width"], r["height"])


def rect_camera_from_cfg(cfg: dict) -> Pinhole:
    rc = cfg["rectified"]
    return Pinhole.from_fov(np.deg2rad(rc["hfov_deg"]), rc["width"], rc["height"])


def load_cameras(scene_dir: Path) -> tuple[dict, EquidistantFisheye]:
    d = json.loads((Path(scene_dir) / "gt" / "cameras.json").read_text())
    fe = None
    out = {}
    for k, v in d["images"].items():
        fe = EquidistantFisheye.from_dict(v["intrinsics"])
        out[k] = {"R": np.array(v["R_world_to_cam"]), "t": np.array(v["t"]), "fisheye": fe}
    return out, fe


def load_homographies(scene_dir: Path) -> tuple[dict, Pinhole]:
    d = json.loads((Path(scene_dir) / "gt" / "floor_homographies.json").read_text())
    return {k: np.array(v) for k, v in d["homographies"].items()}, Pinhole.from_dict(d["K_rect"])


def postprocess_aux(aux: np.ndarray, fe: EquidistantFisheye) -> tuple[np.ndarray, np.ndarray]:
    """Blender aux render (label+1, distance) -> (uint16 label mask, float32 depth)."""
    idx = np.rint(aux[..., 0]).astype(np.int64)
    if np.abs(aux[..., 0] - idx).max() > 1e-3:
        raise ValueError("aux label channel is not integral (anti-aliasing / colour management leaked in)")
    mask = np.where(idx > 0, idx - 1, LABEL_INVALID).astype(np.uint16)
    depth = aux[..., 1].astype(np.float32).copy()
    # outside the image circle -> invalid
    H, W = mask.shape
    v, u = np.mgrid[0:H, 0:W]
    _, inside = fe.unproject(np.stack([u.ravel(), v.ravel()], 1))
    inside = inside.reshape(H, W)
    mask[~inside] = LABEL_INVALID
    depth[mask == LABEL_INVALID] = 0.0
    return mask, depth


def floorplan_gt(spec: dict) -> dict:
    boxes = []
    for b in spec["boxes"]:
        boxes.append({"id": b["id"], "label": b["label"], "center": b["center"], "size": b["size"][:2],
                      "height": b["size"][2], "yaw": b["yaw"],
                      "corners": rect_corners(b["center"], b["size"][:2], b["yaw"]).tolist()})
    return {"room": spec["room"], "boxes": boxes,
            "convention": "size = [w, l]; w along the box's local x axis rotated by yaw (rad, CCW from world +X)"}


def draw_debug(rect_img: np.ndarray, rect_mask: np.ndarray, H: np.ndarray, spec: dict, step: float = 1.0) -> np.ndarray:
    """Rectified image with the GT floor grid (1 m) drawn on floor pixels, box footprints in red."""
    G = np.linalg.inv(H)  # floor -> rectified pixel
    img = rect_img.copy()
    overlay = img.copy()
    (x0, y0), (x1, y1) = spec["room"]["extent_xy"]
    h, w = img.shape[:2]

    def draw_polyline(xy, color, thick, target):
        pts, wgt = apply_homography(G, xy, return_w=True)
        ok = (wgt > 0) & np.all(np.isfinite(pts), 1) & (np.abs(pts) < 1e5).all(1)
        seg = []
        for p, o in zip(pts, ok):
            if o:
                seg.append(p)
            elif len(seg) > 1:
                cv2.polylines(target, [np.round(np.array(seg) * 4).astype(np.int32)], False, color, thick, cv2.LINE_AA, 2)
                seg = []
            else:
                seg = []
        if len(seg) > 1:
            cv2.polylines(target, [np.round(np.array(seg) * 4).astype(np.int32)], False, color, thick, cv2.LINE_AA, 2)

    for X in np.arange(np.ceil(x0), x1 + 1e-9, step):
        draw_polyline(np.column_stack([np.full(200, X), np.linspace(y0, y1, 200)]), (0, 255, 255), 1, overlay)
    for Y in np.arange(np.ceil(y0), y1 + 1e-9, step):
        draw_polyline(np.column_stack([np.linspace(x0, x1, 200), np.full(200, Y)]), (0, 255, 255), 1, overlay)
    floor = rect_mask == 0
    img[floor] = overlay[floor]
    for b in spec["boxes"]:
        c = rect_corners(b["center"], b["size"][:2], b["yaw"])
        c = np.vstack([c, c[:1]])
        dense = np.concatenate([np.linspace(c[i], c[i + 1], 30) for i in range(4)])
        draw_polyline(dense, (0, 0, 255), 1, img)
    cv2.putText(img, "GT floor grid 1 m (yellow, floor pixels only); box footprints Z=0 (red)", (5, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def compute_gt(scene_dir: Path, spec: dict, cfg: dict, write_debug: bool = True) -> dict:
    scene_dir = Path(scene_dir)
    gt_dir = scene_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    fe = fisheye_from_spec(spec)
    pin = rect_camera_from_cfg(cfg)

    cams = {"convention": CONVENTION_TEXT, "images": {}}
    homs = {"definition": HOMOGRAPHY_TEXT, "K_rect": pin.to_dict(),
            "rectified_hfov_deg": cfg["rectified"]["hfov_deg"], "homographies": {}}
    for im in spec["images"]:
        R, t = np.array(im["R_world_to_cam"]), np.array(im["t"])
        cams["images"][im["image_id"]] = {
            "camera": im["camera"], "frame": im["frame"],
            "intrinsics": fe.to_dict(),
            "model": fe.model, "fx": fe.fx, "fy": fe.fy, "cx": fe.cx, "cy": fe.cy,
            "width": fe.width, "height": fe.height, "fov": fe.fov,
            "distortion": {"type": "equidistant", "k": [0.0, 0.0, 0.0, 0.0]},
            "R_world_to_cam": R.tolist(), "t": t.tolist(), "center": im["center"],
            "blender_matrix_world": im["blender_matrix_world"],
        }
        homs["homographies"][im["image_id"]] = image_to_floor_homography(pin.K, R, t).tolist()
    (gt_dir / "cameras.json").write_text(json.dumps(cams, indent=1))
    (gt_dir / "floor_homographies.json").write_text(json.dumps(homs, indent=1))

    fp = floorplan_gt(spec)
    frame = RasterFrame.for_room(spec["room"], cfg["gt"]["floorplan_resolution"])
    fp["raster"] = frame.to_dict()
    (gt_dir / "floorplan.json").write_text(json.dumps(fp, indent=1))
    cv2.imwrite(str(gt_dir / "floorplan.png"), rasterize_boxes(fp["boxes"], frame))

    if write_debug:
        dbg = scene_dir / "debug"
        dbg.mkdir(exist_ok=True)
        for im in spec["images"]:
            k = im["image_id"]
            ip, mp = scene_dir / "images" / f"{k}.png", scene_dir / "masks" / f"{k}.png"
            if not ip.exists() or not mp.exists():
                continue
            img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            r_img = rectify_image(img, fe, pin)
            r_mask = rectify_image(mask, fe, pin, interpolation=cv2.INTER_NEAREST, border_value=LABEL_INVALID)
            cv2.imwrite(str(dbg / f"{k}_rect_grid.png"), draw_debug(r_img, r_mask, np.array(homs["homographies"][k]), spec))
    return {"n_images": len(spec["images"]), "n_boxes": len(spec["boxes"])}


def check_depth_consistency(scene_dir: Path, image_ids: list[str] | None = None, step: int = 4) -> dict:
    """Unproject floor / box-top pixels with GT depth and compare with the GT geometry.

    Floor pixels must land on Z = 0 and agree with the GT homography; this validates the camera
    model, conventions, label masks and depth together.
    """
    scene_dir = Path(scene_dir)
    cams, fe = load_cameras(scene_dir)
    homs, pin = load_homographies(scene_dir)
    zs, hom_err = [], []
    for k in image_ids or sorted(cams):
        dp = scene_dir / "depth" / f"{k}.exr"
        if not dp.exists():
            continue
        depth = read_depth(dp)
        mask = cv2.imread(str(scene_dir / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
        v, u = np.mgrid[0:fe.height:step, 0:fe.width:step]
        sel = mask[v, u] == 0
        uv = np.stack([u[sel], v[sel]], 1).astype(float)
        rays, _ = fe.unproject(uv)
        P_cam = rays * depth[v[sel], u[sel]][:, None]
        R, t = cams[k]["R"], cams[k]["t"]
        P = (P_cam - t) @ R
        zs.append(P[:, 2])
        # through the rectified camera + GT homography
        uv_r, ok = pin.project(world_to_cam(P, R, t))
        Xh = apply_homography(homs[k], uv_r[ok])
        hom_err.append(np.linalg.norm(Xh - P[ok, :2], axis=1))
    zs = np.abs(np.concatenate(zs)) if zs else np.array([np.nan])
    he = np.concatenate(hom_err) if hom_err else np.array([np.nan])
    return {"floor_abs_z_mean_m": float(zs.mean()), "floor_abs_z_p99_m": float(np.percentile(zs, 99)),
            "homography_vs_depth_mean_m": float(he.mean()), "homography_vs_depth_p99_m": float(np.percentile(he, 99)),
            "n_points": int(len(zs))}
