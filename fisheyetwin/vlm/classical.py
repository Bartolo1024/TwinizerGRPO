"""Classical single-image reference for floor-points episodes.

Detect the ArUco floor markers (known black-square size, unknown position) in the episode image,
solve each marker's pose with IPPE_SQUARE, and average the resulting floor normals (in camera
coordinates, oriented towards the camera). The camera-centric frame's tilt/roll depend only on
that normal (geometry/ccf.py), so no world information is needed. Images without a detected
marker fall back to the nadir answer (tilt = roll = 0); ``detected`` says which case applied.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.ccf import tilt_roll_from_rotation


def _detector(dictionary: str):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


_DET = {}


def floor_normal_from_markers(img: np.ndarray, K: np.ndarray, size: float = 0.8,
                              dictionary: str = "DICT_4X4_100") -> tuple[np.ndarray | None, int]:
    if dictionary not in _DET:
        _DET[dictionary] = _detector(dictionary)
    corners, ids, _ = _DET[dictionary].detectMarkers(img)
    if ids is None or not len(ids):
        return None, 0
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    cands, w = [], []
    for c in corners:
        c = c.reshape(4, 2).astype(np.float64)
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, c, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not len(rvecs):
            continue
        sols = []
        for rv, tv in zip(rvecs, tvecs):  # IPPE returns both solutions of the planar flip ambiguity
            nrm = cv2.Rodrigues(rv)[0][:, 2]
            sols.append(nrm if nrm @ (-tv.ravel()) >= 0 else -nrm)  # towards the camera = floor up
        cands.append(sols)
        w.append(abs(cv2.contourArea(c.astype(np.float32))))
    if not cands:
        return None, 0
    # resolve the flip per marker by consensus: start from the largest marker's best solution
    est = cands[int(np.argmax(w))][0]
    for _ in range(3):
        chosen = [max(sols, key=lambda v: v @ est) for sols in cands]
        acc = sum(wi * v for wi, v in zip(w, chosen))
        est = acc / np.linalg.norm(acc)
    return est, len(cands)


def pose_from_normal(n_cam: np.ndarray, frame: str = "image_up") -> tuple[float, float]:
    z = n_cam / np.linalg.norm(n_cam)
    d = np.array([0.0, -1.0, 0.0]) if frame == "image_up" else np.array([0.0, 0.0, 1.0])
    x = d - (d @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])  # ccf -> cam
    t, r, _ = tilt_roll_from_rotation(R, frame)
    return t, r


def classical_answer(img: np.ndarray, ep: dict, size: float = 0.8, dictionary: str = "DICT_4X4_100") -> dict:
    n, k = floor_normal_from_markers(img, np.asarray(ep["K_rect"], float), size, dictionary)
    if n is None:
        return {"tilt_deg": 0.0, "roll_deg": 0.0, "detected": 0}
    t, r = pose_from_normal(n, ep["frame"])
    return {"tilt_deg": t, "roll_deg": r, "detected": k}


# ------------------------------------------------------------------ multi-image (floor map) reference
_SIFT = None


def _rigid_ransac(P, Q, thresh=0.10, iters=500, rng=None):
    """2D rigid transform (R, t) with Q ~ R P + t; RANSAC on point pairs + least-squares refit."""
    rng = rng or np.random.default_rng(0)
    best, best_in = None, None
    n = len(P)
    if n < 3:
        return None, 0
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        dp, dq = P[j] - P[i], Q[j] - Q[i]
        if np.linalg.norm(dp) < 0.2:
            continue
        a = np.arctan2(dq[1], dq[0]) - np.arctan2(dp[1], dp[0])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        t = Q[i] - R @ P[i]
        inl = np.linalg.norm(P @ R.T + t - Q, axis=1) < thresh
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (R, t), inl
    if best is None or best_in.sum() < 3:
        return None, 0
    Pi, Qi = P[best_in], Q[best_in]  # Kabsch refit
    pc, qc = Pi.mean(0), Qi.mean(0)
    U, _, Vt = np.linalg.svd((Pi - pc).T @ (Qi - qc))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    return (R, qc - R @ pc), int(best_in.sum())


def classical_multi_answer(images: list[np.ndarray], ep: dict, min_inliers: int = 8) -> dict:
    """Per image: tilt/roll from markers (nadir if none) -> H_own (pixel -> own CCF). Relative
    placement: SIFT matches between every image pair, both sides mapped to their own CCF floor,
    2D rigid RANSAC (box pixels are outliers through parallax); maximum-inlier spanning tree from
    image 1. Images not connected are placed at the origin with yaw 0. Returns a pose-mode answer
    plus diagnostics."""
    from ..geometry.ccf import homography_from_pose
    from ..geometry.homography import apply_homography

    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=3000)
    K = np.asarray(ep["K_rect"], float)
    n = len(images)
    poses, Hown, feats, det = [], [], [], []
    for img, im in zip(images, ep["images"]):
        a = classical_answer(img, {"K_rect": ep["K_rect"], "frame": ep["frame"]})
        det.append(a.pop("detected"))
        poses.append(a)
        Hown.append(homography_from_pose(K, a["tilt_deg"], a["roll_deg"], im["camera_height"], ep["frame"]))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = (g > 0).astype(np.uint8) * 255
        for u, v in im["points_px"]:  # ignore the drawn discs
            cv2.circle(mask, (int(u), int(v)), 16, 0, -1)
        feats.append(_SIFT.detectAndCompute(g, mask))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    edges = {}
    for i in range(n):
        for j in range(i + 1, n):
            (ki, di), (kj, dj) = feats[i], feats[j]
            if di is None or dj is None or len(ki) < 3 or len(kj) < 3:
                continue
            m = [a for a, b in (p for p in matcher.knnMatch(di, dj, k=2) if len(p) == 2) if a.distance < 0.75 * b.distance]
            if len(m) < min_inliers:
                continue
            pi = np.array([ki[x.queryIdx].pt for x in m])
            pj = np.array([kj[x.trainIdx].pt for x in m])
            Fi, wi = apply_homography(Hown[i], pi, return_w=True)
            Fj, wj = apply_homography(Hown[j], pj, return_w=True)
            ok = (wi > 0) & (wj > 0) & (np.linalg.norm(Fi, axis=1) < 15) & (np.linalg.norm(Fj, axis=1) < 15)
            T, ninl = _rigid_ransac(Fj[ok], Fi[ok])  # j-frame -> i-frame
            if T is not None and ninl >= min_inliers:
                edges[(i, j)] = (T, ninl)
    # maximum-inlier spanning tree from image 0 (Prim)
    place = {0: (np.eye(2), np.zeros(2))}
    while True:
        cand = []
        for (i, j), (T, w) in edges.items():
            if i in place and j not in place:
                R, t = T
                cand.append((w, j, (place[i][0] @ R, place[i][0] @ t + place[i][1])))
            elif j in place and i not in place:
                R, t = T
                Ri = R.T
                cand.append((w, i, (place[j][0] @ Ri, place[j][0] @ (-Ri @ t) + place[j][1])))
        if not cand:
            break
        w, k, T = max(cand, key=lambda c: c[0])
        place[k] = T
    out = []
    for k in range(n):
        R, t = place.get(k, (np.eye(2), np.zeros(2)))
        e = {"image": k + 1, "tilt_deg": poses[k]["tilt_deg"], "roll_deg": poses[k]["roll_deg"]}
        if k > 0:
            e.update({"x": float(t[0]), "y": float(t[1]), "yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))})
        out.append(e)
    return {"answer": {"images": out}, "markers_detected": det, "placed": len(place), "edges": len(edges)}
