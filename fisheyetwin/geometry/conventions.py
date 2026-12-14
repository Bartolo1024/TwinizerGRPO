"""Coordinate conventions: the single place where frames are defined and converted.

World frame
    Right-handed, metres, +Z up. The floor is the plane Z = 0.

Camera frame (used everywhere in Python: OpenCV convention)
    +X right, +Y down, +Z forward (the optical axis).
    Extrinsics are (R, t) with ``X_cam = R @ X_world + t``  ("R_world_to_cam").
    The camera centre in world coordinates is ``C = -R.T @ t``.

Blender camera frame (only inside Blender / when exchanging matrices with it)
    +X right, +Y up, looking along -Z.
    A Blender camera object's ``matrix_world`` maps Blender-camera coordinates to world.

The two camera frames differ by a rotation of 180 degrees about X:
``X_cv = diag(1, -1, -1) @ X_blender_cam``.

Pixel coordinates
    (u, v) with u to the right and v down; the centre of the top-left pixel is (0, 0),
    so pixel (i, j) covers [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5] (OpenCV convention).
"""

from __future__ import annotations

import numpy as np

#: Rotation taking Blender-camera coordinates to OpenCV-camera coordinates (its own inverse).
R_BLCAM_TO_CV = np.diag([1.0, -1.0, -1.0])


def blender_matrix_to_cv_extrinsics(matrix_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a Blender camera ``matrix_world`` (4x4, cam->world, no scale) to OpenCV (R, t)."""
    M = np.asarray(matrix_world, dtype=float)
    R_blcam_to_world = M[:3, :3]
    C = M[:3, 3]
    R = R_BLCAM_TO_CV @ R_blcam_to_world.T
    t = -R @ C
    return R, t


def cv_extrinsics_to_blender_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Inverse of :func:`blender_matrix_to_cv_extrinsics`: OpenCV (R, t) -> Blender ``matrix_world``."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float).reshape(3)
    M = np.eye(4)
    M[:3, :3] = (R_BLCAM_TO_CV @ R).T  # blcam -> world
    M[:3, 3] = camera_center(R, t)
    return M


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.asarray(R).T @ np.asarray(t).reshape(3)


def extrinsics_from_center(R: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(R, dtype=float)
    return R, -R @ np.asarray(C, dtype=float).reshape(3)


def world_to_cam(points_world: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Transform (N, 3) world points into the OpenCV camera frame."""
    P = np.asarray(points_world, dtype=float).reshape(-1, 3)
    return P @ np.asarray(R).T + np.asarray(t).reshape(1, 3)


def cam_to_world(points_cam: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    P = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    return (P - np.asarray(t).reshape(1, 3)) @ np.asarray(R)


def rotation_look_at(forward: np.ndarray, up_hint: np.ndarray = (0.0, 1.0, 0.0)) -> np.ndarray:
    """R_world_to_cam (OpenCV) for a camera whose optical axis (+Z_cam) points along ``forward``.

    ``up_hint`` is a world direction that should appear "up" in the image (i.e. along -Y_cam)
    as far as possible. For a camera looking straight down use a horizontal up_hint.
    """
    z = np.asarray(forward, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.asarray(up_hint, dtype=float)
    # image "down" (+Y_cam) is opposite to up, made orthogonal to the optical axis
    y = -(up - np.dot(up, z) * z)
    n = np.linalg.norm(y)
    if n < 1e-9:
        raise ValueError("up_hint is parallel to forward")
    y /= n
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=0)  # rows are the camera axes expressed in world


def rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) (polar decomposition via SVD)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R
