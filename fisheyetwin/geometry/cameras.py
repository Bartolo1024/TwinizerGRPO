"""Camera models: equidistant fisheye (matching Blender/Cycles "Fisheye Equidistant") and pinhole.

Equidistant fisheye, OpenCV camera frame (see ``conventions``):
    theta = angle between the ray and +Z (optical axis)
    phi   = atan2(y, x)
    u = cx + fx * theta * cos(phi)
    v = cy + fy * theta * sin(phi)
This is exactly ``cv2.fisheye`` with all distortion coefficients zero, but it is valid for
theta >= 90 degrees too (cv2.fisheye goes through x/z and so cannot).

Blender: a panoramic camera of type FISHEYE_EQUIDISTANT with field of view ``fov`` (radians)
maps the image circle of diameter = image width (square images) to theta in [0, fov/2],
so fx = fy = width / fov (pixels per radian) and the principal point is the image centre,
(width/2 - 0.5, height/2 - 0.5) in our pixel-centre convention. This was verified by
rendering emissive spheres (see ``blender_scripts/calib_spheres.py`` and the M2 test).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EquidistantFisheye:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    fov: float  # full field of view (radians); rays with theta > fov/2 are not imaged

    model = "fisheye_equidistant"

    @classmethod
    def from_blender(cls, fov: float, width: int, height: int) -> "EquidistantFisheye":
        """Intrinsics of a Blender FISHEYE_EQUIDISTANT camera (square images, sensor fit AUTO)."""
        if width != height:
            raise ValueError("only square fisheye images are supported/verified")
        f = width / fov
        return cls(fx=f, fy=f, cx=width / 2.0 - 0.5, cy=height / 2.0 - 0.5,
                   width=int(width), height=int(height), fov=float(fov))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model"] = self.model
        d["distortion"] = {"type": "equidistant", "k": [0.0, 0.0, 0.0, 0.0]}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EquidistantFisheye":
        return cls(fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"],
                   width=int(d["width"]), height=int(d["height"]), fov=d["fov"])

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) camera-frame points. Returns (uv (N, 2), valid (N,) bool).

        ``valid`` is False for points outside the field of view, at the origin, or outside
        the image rectangle.
        """
        P = np.asarray(points_cam, dtype=float).reshape(-1, 3)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        rxy = np.hypot(x, y)
        theta = np.arctan2(rxy, z)
        with np.errstate(invalid="ignore", divide="ignore"):
            cphi = np.where(rxy > 0, x / rxy, 1.0)
            sphi = np.where(rxy > 0, y / rxy, 0.0)
        u = self.cx + self.fx * theta * cphi
        v = self.cy + self.fy * theta * sphi
        uv = np.stack([u, v], axis=1)
        norm = np.linalg.norm(P, axis=1)
        valid = (norm > 0) & (theta <= self.fov / 2 + 1e-12)
        valid &= (u >= -0.5) & (u <= self.width - 0.5) & (v >= -0.5) & (v <= self.height - 0.5)
        return uv, valid

    def unproject(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) -> unit rays (N, 3) in the camera frame, plus a validity mask
        (inside the image circle, i.e. theta <= fov/2)."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        a = (uv[:, 0] - self.cx) / self.fx
        b = (uv[:, 1] - self.cy) / self.fy
        theta = np.hypot(a, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            cphi = np.where(theta > 0, a / theta, 1.0)
            sphi = np.where(theta > 0, b / theta, 0.0)
        st = np.sin(theta)
        rays = np.stack([st * cphi, st * sphi, np.cos(theta)], axis=1)
        valid = theta <= self.fov / 2 + 1e-12
        return rays, valid


@dataclass(frozen=True)
class Pinhole:
    """Ideal pinhole camera (no distortion). Used as the virtual *rectified* camera."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    model = "pinhole"

    @classmethod
    def from_fov(cls, hfov: float, width: int, height: int) -> "Pinhole":
        """Square pixels; ``hfov`` is the horizontal FOV measured between the outer pixel edges."""
        f = (width / 2.0) / np.tan(hfov / 2.0)
        return cls(fx=f, fy=f, cx=width / 2.0 - 0.5, cy=height / 2.0 - 0.5,
                   width=int(width), height=int(height))

    @classmethod
    def from_K(cls, K: np.ndarray, width: int, height: int) -> "Pinhole":
        K = np.asarray(K, dtype=float)
        return cls(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], width=int(width), height=int(height))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model"] = self.model
        d["K"] = self.K.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Pinhole":
        return cls(fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"], width=int(d["width"]), height=int(d["height"]))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def scaled(self, s: float) -> "Pinhole":
        """Same field of view at ``s`` times the resolution (pixel-centre convention kept)."""
        w, h = int(round(self.width * s)), int(round(self.height * s))
        sx, sy = w / self.width, h / self.height
        return Pinhole(fx=self.fx * sx, fy=self.fy * sy,
                       cx=(self.cx + 0.5) * sx - 0.5, cy=(self.cy + 0.5) * sy - 0.5, width=w, height=h)

    def project(self, points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = np.asarray(points_cam, dtype=float).reshape(-1, 3)
        z = P[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            u = self.fx * P[:, 0] / z + self.cx
            v = self.fy * P[:, 1] / z + self.cy
        uv = np.stack([u, v], axis=1)
        valid = (z > 1e-12) & (u >= -0.5) & (u <= self.width - 0.5) & (v >= -0.5) & (v <= self.height - 0.5)
        return uv, valid

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        """Pixels -> unit rays."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        r = np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], axis=1)
        return r / np.linalg.norm(r, axis=1, keepdims=True)


def pixel_grid(width: int, height: int, step: float = 1.0, offset: float = 0.0) -> np.ndarray:
    """(N, 2) pixel-centre coordinates of a regular grid."""
    us = np.arange(offset, width, step)
    vs = np.arange(offset, height, step)
    U, V = np.meshgrid(us, vs)
    return np.stack([U.ravel(), V.ravel()], axis=1)
