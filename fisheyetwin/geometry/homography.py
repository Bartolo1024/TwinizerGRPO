"""Floor homographies.

DEFINITION (used for ground truth, solver outputs and rewards)
-----------------------------------------------------------------
Each fisheye image is rectified to a virtual pinhole camera with intrinsics ``K_rect`` and the
*same pose* (R, t) as the fisheye camera (see ``rectify.py``). The floor homography ``H`` maps
homogeneous pixel coordinates of the **rectified** image to homogeneous floor coordinates in
world metres:

    [X, Y, 1]^T  ~  H @ [u, v, 1]^T,     floor = world plane Z = 0.

With r1, r2 the first two columns of R (world->camera, OpenCV convention) this is

    H = (K_rect @ [r1 r2 t])^-1.

H is defined up to scale. Ground-truth files store it normalised to unit Frobenius norm, with
the sign chosen so that the principal point maps to a positive homogeneous w. Solvers may use
any scale/sign: rewards are invariant to both.

Pixels whose viewing ray does not hit the floor in front of the camera (above the horizon)
still map to *some* projective point; rewards only evaluate pixels that see the floor according
to the GT masks.
"""

from __future__ import annotations

import numpy as np

from .conventions import nearest_rotation


def floor_to_image_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """G = K [r1 r2 t]: floor (X, Y, 1) -> rectified pixel (u, v, 1)."""
    R = np.asarray(R, dtype=float)
    return np.asarray(K, dtype=float) @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, dtype=float).reshape(3)])


def normalize_homography(H: np.ndarray, K: np.ndarray | None = None) -> np.ndarray:
    """Unit Frobenius norm; sign so that the principal point (or image origin) has w > 0."""
    H = np.asarray(H, dtype=float)
    H = H / np.linalg.norm(H)
    p0 = np.array([K[0, 2], K[1, 2], 1.0]) if K is not None else np.array([0.0, 0.0, 1.0])
    if (H @ p0)[2] < 0:
        H = -H
    return H


def image_to_floor_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The task's H: rectified pixel -> floor (metres), normalised."""
    return normalize_homography(np.linalg.inv(floor_to_image_homography(K, R, t)), K)


def apply_homography(H: np.ndarray, pts: np.ndarray, return_w: bool = False):
    """Map (N, 2) points with a 3x3 homography. Points mapping to w = 0 become inf."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    ph = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(H, dtype=float).T
    w = ph[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ph[:, :2] / w[:, None]
    out[~np.isfinite(out)] = np.inf
    return (out, w) if return_w else out


def pose_from_floor_homography(H_img_to_floor: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover (R, t) (world->cam, OpenCV) from an image->floor homography and known intrinsics.

    Uses the standard planar decomposition K^-1 H^-1 = s [r1 r2 t], picks the sign with the
    floor in front of the camera, and projects [r1 r2 r1xr2] onto SO(3). The camera is assumed
    to be above the floor (Z_C > 0): if the decomposition puts it below, the solution is
    mirrored (this happens only for garbage input).
    """
    G = np.linalg.inv(np.asarray(K, dtype=float)) @ np.linalg.inv(np.asarray(H_img_to_floor, dtype=float))
    s = 2.0 / (np.linalg.norm(G[:, 0]) + np.linalg.norm(G[:, 1]))
    G = G * s
    # floor points must be in front of the camera: t_z (= depth of world origin) sign is not
    # enough in general, use the depth of a floor point seen at the principal ray instead.
    r1, r2, t = G[:, 0], G[:, 1], G[:, 2]
    R = nearest_rotation(np.column_stack([r1, r2, np.cross(r1, r2)]))
    C = -R.T @ t
    if C[2] < 0:  # wrong overall sign
        G = -G
        r1, r2, t = G[:, 0], G[:, 1], G[:, 2]
        R = nearest_rotation(np.column_stack([r1, r2, np.cross(r1, r2)]))
    return R, t


def homography_from_correspondences(img_pts: np.ndarray, floor_pts: np.ndarray) -> np.ndarray:
    """Least-squares DLT (normalised) image->floor homography from >= 4 correspondences."""
    import cv2

    H, _ = cv2.findHomography(np.asarray(img_pts, np.float64), np.asarray(floor_pts, np.float64), 0)
    return H
