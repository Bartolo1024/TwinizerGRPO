"""Camera-centric floor frame (CCF) for single-image episodes.

Absolute world coordinates cannot be recovered from one image, so single-image tasks are posed
in a frame attached to the camera:

* origin: the floor point directly below the camera centre; Z up; metres;
* +X: a horizontal direction fixed by the camera (see ``frame``), +Y = Z x X (to the left).

Two choices of +X (``frame``):

``"image_up"`` (default)
    +X = floor projection of the image's *up* direction (-Y_cam). Well defined for every camera
    that looks downward (optical axis below the horizon) and continuous through nadir. The
    camera pose is then two tilts of the optical axis away from straight down:
    ``tilt`` (towards +X, i.e. towards the top of the image) and ``roll`` (towards +Y, the image
    left). ``R_cam_to_ccf = M0 @ Rx(tilt) @ Ry(-roll)``, with M0 the nadir camera whose image-up
    is +X (x_cam = -Y, y_cam = -X, z_cam = -Z).
``"forward"``
    +X = floor projection of the optical axis (the definition in the Phase-2 spec). The pose is
    ``tilt`` = angle between the optical axis and straight down (>= 0) and ``roll`` = rotation
    about the optical axis relative to the un-rolled camera, whose image-up direction lies in
    the vertical X-Z plane pointing forward/up: ``R_cam_to_ccf = F(tilt) @ Rz(roll)``.
    Singular at nadir: for small tilts the X axis is set by an almost invisible tilt direction.

In both frames the camera centre is (0, 0, h) and the rectified-pixel -> CCF floor homography is
``H = (K [r1 r2 t])^-1`` with R = R_ccf_to_cam, t = -R @ (0, 0, h).
"""

from __future__ import annotations

import numpy as np

from .homography import image_to_floor_homography

FRAMES = ("image_up", "forward")
M0 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]).T  # columns = cam axes in CCF (nadir, up=+X)


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _forward_base(tilt):
    """Un-rolled camera tilted by ``tilt`` towards +X (cam -> CCF columns)."""
    z = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
    up = np.array([np.cos(tilt), 0.0, np.sin(tilt)])  # image-up (-y_cam), forward/up in the X-Z plane
    y = -up
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotation_from_tilt_roll(tilt_deg: float, roll_deg: float, frame: str = "image_up") -> np.ndarray:
    """R_ccf_to_cam (OpenCV camera convention)."""
    t, r = np.deg2rad(tilt_deg), np.deg2rad(roll_deg)
    if frame == "image_up":
        R_c2f = M0 @ _rx(t) @ _ry(-r)
    elif frame == "forward":
        R_c2f = _forward_base(t) @ _rz(r)
    else:
        raise ValueError(frame)
    return R_c2f.T


def tilt_roll_from_rotation(R_ccf_to_cam: np.ndarray, frame: str = "image_up") -> tuple[float, float, float]:
    """Inverse of :func:`rotation_from_tilt_roll`. Returns (tilt_deg, roll_deg, residual) where the
    residual is the norm of the rotation left over (0 for a rotation that is consistent with the
    frame definition)."""
    R_c2f = np.asarray(R_ccf_to_cam).T
    if frame == "image_up":
        A = M0.T @ R_c2f  # = Rx(t) @ Ry(-r)
        # Rx(t) Ry(-r) = [[cr, 0, -sr], [st*sr, ct, st*cr], [-ct*sr, st, ct*cr]]
        r = np.arctan2(-A[0, 2], A[0, 0])
        t = np.arctan2(A[2, 1], A[1, 1])
    else:
        z = R_c2f[:, 2]
        t = np.arccos(np.clip(-z[2], -1, 1))
        A = _forward_base(t).T @ R_c2f  # = Rz(r)
        r = np.arctan2(A[1, 0], A[0, 0])
    t_deg, r_deg = float(np.rad2deg(t)), float(np.rad2deg(r))
    res = float(np.linalg.norm(rotation_from_tilt_roll(t_deg, r_deg, frame).T - R_c2f))
    return t_deg, r_deg, res


def world_to_ccf_transform(R_w2c: np.ndarray, C: np.ndarray, frame: str = "image_up") -> tuple[np.ndarray, np.ndarray]:
    """(A (3x3), origin (3,)) such that p_ccf = A @ (p_world - origin). Z stays Z."""
    R = np.asarray(R_w2c, float)
    d = -R[1] if frame == "image_up" else R[2]  # image-up direction or optical axis, in world
    h = np.array([d[0], d[1], 0.0])
    n = np.linalg.norm(h)
    if n < 1e-9:
        raise ValueError(f"CCF X axis undefined for this camera (frame={frame})")
    X = h / n
    Z = np.array([0.0, 0.0, 1.0])
    Y = np.cross(Z, X)
    A = np.stack([X, Y, Z])
    origin = np.array([C[0], C[1], 0.0])
    return A, origin


def ccf_pose(R_w2c: np.ndarray, C: np.ndarray, frame: str = "image_up") -> dict:
    """Camera pose in its CCF: height, tilt, roll, R_ccf_to_cam, t, and the world->CCF transform."""
    A, origin = world_to_ccf_transform(R_w2c, C, frame)
    R = np.asarray(R_w2c) @ A.T  # ccf -> cam
    h = float(C[2])
    tilt, roll, res = tilt_roll_from_rotation(R, frame)
    t = -R @ np.array([0.0, 0.0, h])
    return {"frame": frame, "height": h, "tilt_deg": tilt, "roll_deg": roll, "residual": res,
            "R_ccf_to_cam": R, "t": t, "A_world_to_ccf": A, "origin_world": origin}


def homography_from_pose(K: np.ndarray, tilt_deg: float, roll_deg: float, height: float,
                         frame: str = "image_up") -> np.ndarray:
    """Rectified pixel -> CCF floor homography for a camera at ``height`` with the given tilts."""
    R = rotation_from_tilt_roll(tilt_deg, roll_deg, frame)
    t = -R @ np.array([0.0, 0.0, float(height)])
    return image_to_floor_homography(K, R, t)


def world_xy_to_ccf(xy: np.ndarray, A: np.ndarray, origin: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    P = np.column_stack([xy - origin[:2], np.zeros(len(xy))])
    return (P @ A.T)[:, :2]
