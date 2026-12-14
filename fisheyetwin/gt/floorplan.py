"""Top-down floor-plan rasters.

Raster convention (also used by rewards and exports): the raster covers the XY rectangle
``[x0, x1] x [y0, y1]`` at ``res`` metres/pixel, north-up: pixel (row i, col j) has its centre at
``X = x0 + (j + 0.5) * res``, ``Y = y1 - (i + 0.5) * res``.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.shapes import rect_corners


class RasterFrame:
    def __init__(self, x0, y0, x1, y1, res):
        self.x0, self.y0, self.x1, self.y1, self.res = float(x0), float(y0), float(x1), float(y1), float(res)
        self.width = int(np.ceil((x1 - x0) / res))
        self.height = int(np.ceil((y1 - y0) / res))

    @classmethod
    def for_room(cls, room: dict, res: float, margin: float = 0.0):
        (x0, y0), (x1, y1) = room["extent_xy"]
        return cls(x0 - margin, y0 - margin, x1 + margin, y1 + margin, res)

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        """Continuous pixel coordinates (col, row) in the pixel-centre convention."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return np.stack([(xy[:, 0] - self.x0) / self.res - 0.5, (self.y1 - xy[:, 1]) / self.res - 0.5], axis=1)

    def px_to_world(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, dtype=float).reshape(-1, 2)
        return np.stack([self.x0 + (px[:, 0] + 0.5) * self.res, self.y1 - (px[:, 1] + 0.5) * self.res], axis=1)

    def cell_centers(self) -> np.ndarray:
        """(H, W, 2) world XY of all cell centres."""
        j, i = np.meshgrid(np.arange(self.width), np.arange(self.height))
        return self.px_to_world(np.stack([j.ravel(), i.ravel()], 1)).reshape(self.height, self.width, 2)

    def to_dict(self):
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "res": self.res,
                "width": self.width, "height": self.height, "convention": "north-up; row 0 = max Y"}


def rasterize_boxes(boxes: list[dict], frame: RasterFrame, value=255, labels: bool = False,
                    supersample: int = 4) -> np.ndarray:
    """Rasterise oriented rectangles ({center, size, yaw}) into a uint8 mask (or uint16 labels 1..n).

    Pixels are filled when their area coverage is >= 50 % (supersampled exact inside test).
    """
    ss = supersample
    out = np.zeros((frame.height, frame.width), np.uint16 if labels else np.uint8)
    for k, b in enumerate(boxes):
        corners = rect_corners(b["center"], b["size"][:2], b["yaw"])
        px = frame.world_to_px(corners)
        lo = np.floor(px.min(0)).astype(int) - 1
        hi = np.ceil(px.max(0)).astype(int) + 2
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [frame.width, frame.height])
        if np.any(hi <= lo):
            continue
        # supersampled cell centres -> box-local coordinates -> exact inside test
        offs = (np.arange(ss) + 0.5) / ss - 0.5
        cols = (np.arange(lo[0], hi[0])[:, None] + offs[None, :]).ravel()
        rows = (np.arange(lo[1], hi[1])[:, None] + offs[None, :]).ravel()
        C, Rr = np.meshgrid(cols, rows)
        xy = frame.px_to_world(np.stack([C.ravel(), Rr.ravel()], 1)) - np.asarray(b["center"], float)
        c, s_ = np.cos(b["yaw"]), np.sin(b["yaw"])
        lx = xy[:, 0] * c + xy[:, 1] * s_
        ly = -xy[:, 0] * s_ + xy[:, 1] * c
        inside = (np.abs(lx) <= b["size"][0] / 2) & (np.abs(ly) <= b["size"][1] / 2)
        cov = inside.reshape(hi[1] - lo[1], ss, hi[0] - lo[0], ss).mean(axis=(1, 3))
        region = out[lo[1]:hi[1], lo[0]:hi[0]]
        region[cov >= 0.5] = (k + 1) if labels else value
    return out
