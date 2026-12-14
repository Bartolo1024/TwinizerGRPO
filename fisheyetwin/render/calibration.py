"""Empirical check that the Python fisheye model matches Blender's FISHEYE_EQUIDISTANT camera.

Small emissive spheres are placed at known 3D points, rendered by Blender, their intensity
centroids detected, and compared with the Python projection of the sphere centres.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..geometry.cameras import EquidistantFisheye
from ..geometry.conventions import cv_extrinsics_to_blender_matrix, rotation_look_at, world_to_cam
from .blender import run_blender


def make_calibration_spec(seed=0, width=640, fov_deg=180.0, theta_max_deg=85.0, tilt_deg=20.0,
                          samples=64, device="auto", radius_px=2.5):
    rng = np.random.default_rng(seed)
    fov = np.deg2rad(fov_deg)
    fe = EquidistantFisheye.from_blender(fov, width, width)
    # a generic (tilted, rotated) camera pose
    tilt = np.deg2rad(tilt_deg)
    az = rng.uniform(0, 2 * np.pi)
    fwd = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
    yaw = rng.uniform(0, 2 * np.pi)
    R = rotation_look_at(fwd, (np.cos(yaw), np.sin(yaw), 0))
    C = np.array([1.0, -2.0, 4.0])
    t = -R @ C
    spheres = []
    rays = [np.array([0.0, 0.0, 1.0])]
    for th in np.linspace(10, theta_max_deg, 7):
        for k, ph in enumerate(np.linspace(0, 360, 8, endpoint=False)):
            ph = np.deg2rad(ph + rng.uniform(-15, 15) + 22.5 * (int(th) % 2))
            th_r = np.deg2rad(th)
            rays.append(np.array([np.sin(th_r) * np.cos(ph), np.sin(th_r) * np.sin(ph), np.cos(th_r)]))
    for r in rays:
        d = rng.uniform(2.0, 6.0)
        p_cam = r * d
        p_world = R.T @ (p_cam - t)
        spheres.append({"center": p_world.tolist(), "radius": float(radius_px / fe.fx * d)})
    return {
        "width": width, "height": width, "fov": fov, "samples": samples, "device": device,
        "R_world_to_cam": R.tolist(), "t": t.tolist(),
        "camera_matrix_world": cv_extrinsics_to_blender_matrix(R, t).tolist(),
        "spheres": spheres,
    }


def detect_centroids(img: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    imgf = img.astype(np.float64)
    imgf /= np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    n, lab = cv2.connectedComponents((imgf > thresh).astype(np.uint8), connectivity=8)
    ys, xs = np.indices(img.shape)
    cents = []
    for i in range(1, n):
        m = lab == i
        w = imgf[m]
        cents.append([(xs[m] * w).sum() / w.sum(), (ys[m] * w).sum() / w.sum()])
    return np.array(cents).reshape(-1, 2)


def evaluate_calibration(spec: dict, image: np.ndarray) -> dict:
    fe = EquidistantFisheye.from_blender(spec["fov"], spec["width"], spec["height"])
    R, t = np.array(spec["R_world_to_cam"]), np.array(spec["t"])
    centers = np.array([s["center"] for s in spec["spheres"]])
    pred, valid = fe.project(world_to_cam(centers, R, t))
    det = detect_centroids(image)
    # match predictions to detections (nearest neighbour, must be mutual and < 5 px)
    errs, thetas = [], []
    pc = world_to_cam(centers, R, t)
    th = np.degrees(np.arctan2(np.hypot(pc[:, 0], pc[:, 1]), pc[:, 2]))
    signed = []
    for i, p in enumerate(pred):
        if not valid[i] or len(det) == 0:
            continue
        d = np.linalg.norm(det - p, axis=1)
        j = int(np.argmin(d))
        if d[j] < 5.0 and np.argmin(np.linalg.norm(pred - det[j], axis=1)) == i:
            errs.append(d[j])
            thetas.append(th[i])
            signed.append(det[j] - p)
    errs = np.array(errs)
    signed = np.array(signed).reshape(-1, 2)
    return {
        "n_spheres": int(len(centers)), "n_detected": int(len(det)), "n_matched": int(len(errs)),
        "mean_px": float(errs.mean()) if len(errs) else float("inf"),
        "max_px": float(errs.max()) if len(errs) else float("inf"),
        "median_px": float(np.median(errs)) if len(errs) else float("inf"),
        "mean_signed_du_dv": signed.mean(0).tolist() if len(errs) else None,
        "theta_max_deg": float(max(thetas)) if thetas else None,
        "per_sphere": [{"theta_deg": float(a), "err_px": float(b)} for a, b in zip(thetas, errs)],
    }


def run_calibration(out_dir: str | Path, blender_exe="blender", **kw) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = make_calibration_spec(**kw)
    (out_dir / "calib_spec.json").write_text(json.dumps(spec, indent=1))
    img_path = out_dir / "calib.png"
    _, dt = run_blender("calib_spheres.py", [out_dir / "calib_spec.json", img_path], exe=blender_exe,
                        log_path=out_dir / "calib_blender.log")
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = img[..., 0]
    res = evaluate_calibration(spec, img)
    res["render_seconds"] = dt
    (out_dir / "calib_result.json").write_text(json.dumps(res, indent=1))
    return res
