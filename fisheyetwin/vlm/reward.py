"""Reward for floor-points episodes (both output modes).

H recovery
  points: exact 4-point DLT from the marker pixels to the predicted CCF coordinates.
  pose:   H from (tilt, roll), the given camera height and K_rect (geometry/ccf.py).
Metrics
  mean_err_m        mean floor error of H_pred over the episode's evaluation pixels (visible floor
                    within max_point_range of the camera foot point), each capped at max_point_error;
                    pixels that H_pred maps beyond its horizon get the cap.
  point_err_m       error at each of the 4 marked points (direct in points mode, via H in pose mode).
  success@Dcm       all 4 point errors <= D.
Reward = exp(-mean_err_m / tau); 0 for a format failure or a degenerate answer.
Degenerate (points mode): two points within 1 cm, 3 points within 1 cm of a line, singular H,
or a mirrored H (orientation opposite to every physical camera looking at the floor).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..geometry.ccf import homography_from_pose
from ..geometry.homography import apply_homography
from . import vlm_cfg
from .episodes import point_line_dist
from .parser import parse_completion


def dlt4(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Normalised DLT homography src -> dst from >= 4 points; None if (near) rank deficient."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    Ts, Td = norm(src), norm(dst)
    a = apply_homography(Ts, src)
    b = apply_homography(Td, dst)
    A = []
    for (x, y), (u, v) in zip(a, b):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, S, Vt = np.linalg.svd(np.asarray(A))
    if S[-2] < 1e-9 * S[0]:  # solution not unique
        return None
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    if abs(np.linalg.det(H / np.linalg.norm(H))) < 1e-12:
        return None
    return H / np.linalg.norm(H)


def jacobian_sign(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Sign of det(d floor / d pixel) at pixels (orientation of the mapping)."""
    H = np.asarray(H, float)
    e = 0.5
    p0 = apply_homography(H, px)
    px_ = apply_homography(H, px + [e, 0]) - p0
    py_ = apply_homography(H, px + [0, e]) - p0
    return np.sign(px_[:, 0] * py_[:, 1] - px_[:, 1] * py_[:, 0])


def mapped_errors(H, px, gt_xy, H_gt, cap):
    pred, w = apply_homography(H, px, return_w=True)
    _, w_gt = apply_homography(H_gt, px, return_w=True)
    err = np.linalg.norm(pred - gt_xy, axis=1)
    bad = ~np.isfinite(err) | (np.sign(w) != np.sign(w_gt)) | (w == 0)
    return np.where(bad, cap, np.minimum(err, cap))


def answer_homography(ans: dict, ep: dict, mode: str) -> tuple[np.ndarray | None, str | None]:
    K = np.asarray(ep["K_rect"], float)
    if mode == "pose":
        return homography_from_pose(K, ans["tilt_deg"], ans["roll_deg"], ep["camera_height"], ep["frame"]), None
    P = np.asarray(ans["points"], float)
    for i, j in combinations(range(4), 2):
        if np.linalg.norm(P[i] - P[j]) < 0.01:
            return None, "repeated points"
    for i, j, k in combinations(range(4), 3):
        if min(point_line_dist(P[a], P[b], P[c]) for a, b, c in ((i, j, k), (j, k, i), (k, i, j))) < 0.01:
            return None, "collinear points"
    px = np.asarray(ep["points_px"], float)
    H = dlt4(px, P)
    if H is None:
        return None, "singular homography"
    H_gt = np.asarray(ep["gt"]["H"], float)
    if np.any(jacobian_sign(H, px) != jacobian_sign(H_gt, px)):
        return None, "mirrored or folded homography"
    return H, None


def score_answer(ans: dict | None, ep: dict, mode: str, cfg: dict | None = None) -> dict:
    vc = vlm_cfg(cfg)
    cap, tau = float(vc["max_point_error"]), float(vc["tau"])
    ths = [float(x) for x in vc["success_thresholds"]]
    out = {"reward": 0.0, "format_ok": ans is not None, "degenerate": None, "mean_err_m": cap,
           "point_err_m": [cap] * 4, "max_point_err_m": cap,
           **{f"success@{int(round(d * 100))}cm": False for d in ths}}
    if ans is None:
        return out
    H, why = answer_homography(ans, ep, mode)
    if H is None:
        out["degenerate"] = why
        return out
    H_gt = np.asarray(ep["gt"]["H"], float)
    ev = np.asarray(ep["gt"]["eval_px"], float).reshape(-1, 2)
    gt_ev = apply_homography(H_gt, ev)
    mean_err = float(mapped_errors(H, ev, gt_ev, H_gt, cap).mean()) if len(ev) else cap
    px = np.asarray(ep["points_px"], float)
    gt_pts = np.asarray(ep["gt"]["points_ccf"], float)
    if mode == "points":
        perr = np.minimum(np.linalg.norm(np.asarray(ans["points"], float) - gt_pts, axis=1), cap)
    else:
        perr = mapped_errors(H, px, gt_pts, H_gt, cap)
    out.update({"reward": float(np.exp(-mean_err / tau)), "mean_err_m": mean_err, "point_err_m": perr.tolist(),
                "max_point_err_m": float(perr.max()),
                **{f"success@{int(round(d * 100))}cm": bool(perr.max() <= d) for d in ths}})
    return out


def score_completion(text: str, ep: dict, mode: str, cfg: dict | None = None) -> dict:
    ans, info = parse_completion(text, mode, ep["frame"])
    r = score_answer(ans, ep, mode, cfg)
    r["format_error"] = info["error"]
    r["has_think"] = info["has_think"]
    return r


def reference_answer(ep: dict, mode: str, kind: str, **kw) -> dict:
    """Answers of the reference rows: 'gt', 'nadir' (tilt = roll = 0), 'pose' (given tilt/roll)."""
    if kind == "gt":
        t, r = ep["gt"]["tilt_deg"], ep["gt"]["roll_deg"]
    elif kind == "nadir":
        t, r = 0.0, 0.0
    elif kind == "pose":
        t, r = kw["tilt_deg"], kw["roll_deg"]
    else:
        raise ValueError(kind)
    if mode == "pose":
        return {"tilt_deg": float(t), "roll_deg": float(r)}
    H = homography_from_pose(np.asarray(ep["K_rect"], float), t, r, ep["camera_height"], ep["frame"])
    if kind == "gt":
        return {"points": ep["gt"]["points_ccf"]}
    return {"points": apply_homography(H, np.asarray(ep["points_px"], float)).tolist()}
