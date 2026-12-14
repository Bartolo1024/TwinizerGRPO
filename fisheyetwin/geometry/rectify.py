"""Rectification of equidistant fisheye images to a virtual pinhole camera with the same pose."""

from __future__ import annotations

import cv2
import numpy as np

from .cameras import EquidistantFisheye, Pinhole, pixel_grid


def rectify_maps(fisheye: EquidistantFisheye, pinhole: Pinhole,
                 R_rect_to_cam: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lookup maps for ``cv2.remap``: for every rectified pixel, the fisheye pixel it samples.

    ``R_rect_to_cam`` optionally rotates the virtual camera relative to the fisheye camera
    (identity = same pose, which is what the floor-homography definition uses).
    Returns (map_x, map_y, valid) with float32 maps of shape (H_rect, W_rect).
    """
    uv = pixel_grid(pinhole.width, pinhole.height)
    rays = pinhole.unproject(uv)
    if R_rect_to_cam is not None:
        rays = rays @ np.asarray(R_rect_to_cam, dtype=float).T
    src, valid = fisheye.project(rays)
    shape = (pinhole.height, pinhole.width)
    map_x = src[:, 0].reshape(shape).astype(np.float32)
    map_y = src[:, 1].reshape(shape).astype(np.float32)
    return map_x, map_y, valid.reshape(shape)


def rectify_image(image: np.ndarray, fisheye: EquidistantFisheye, pinhole: Pinhole,
                  interpolation: int = cv2.INTER_LINEAR, border_value=0,
                  R_rect_to_cam: np.ndarray | None = None) -> np.ndarray:
    """Rectify a fisheye image (any dtype/channels). Use ``cv2.INTER_NEAREST`` for label masks."""
    map_x, map_y, valid = rectify_maps(fisheye, pinhole, R_rect_to_cam)
    out = cv2.remap(image, map_x, map_y, interpolation=interpolation,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)
    if not valid.all():
        out[~valid] = border_value
    return out
