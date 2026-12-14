"""Oriented rectangles (box footprints) in world XY."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon


def rect_corners(center, size, yaw) -> np.ndarray:
    """(4, 2) corners, counter-clockwise. ``size`` = (w, l): w along the rotated x axis."""
    cx, cy = center
    w, l = size[0], size[1]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-w / 2, -l / 2], [w / 2, -l / 2], [w / 2, l / 2], [-w / 2, l / 2]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])


def rect_polygon(center, size, yaw) -> Polygon:
    return Polygon(rect_corners(center, size, yaw))


def canonical_rect(size, yaw) -> tuple[float, float, float]:
    """Canonical (w, l, yaw) with w >= l and yaw in [-pi/2, pi/2): rectangles are symmetric."""
    w, l = float(size[0]), float(size[1])
    if l > w:
        w, l = l, w
        yaw = yaw + np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return w, l, float(yaw)


def yaw_difference(yaw_a: float, yaw_b: float, period: float = np.pi) -> float:
    d = (yaw_a - yaw_b) % period
    return float(min(d, period - d))
