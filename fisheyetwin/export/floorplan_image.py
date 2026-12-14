"""Top-down floor-plan images (GT, prediction, overlay)."""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.shapes import rect_corners
from ..gt.floorplan import RasterFrame, rasterize_boxes


def floorplan_rgba(boxes: list[dict], frame: RasterFrame, color=(0, 200, 0), alpha=200) -> np.ndarray:
    """BGRA image: filled footprints in ``color`` (BGR), transparent elsewhere."""
    m = rasterize_boxes(boxes, frame) > 0
    out = np.zeros((frame.height, frame.width, 4), np.uint8)
    out[m, :3] = color
    out[m, 3] = alpha
    return out


def overlay_image(gt_boxes: list[dict], pred_boxes: list[dict], frame: RasterFrame) -> np.ndarray:
    """GT footprints green, predicted red, overlap yellow; outlines of predictions in white."""
    g = rasterize_boxes(gt_boxes, frame) > 0
    p = rasterize_boxes(pred_boxes, frame) > 0
    img = np.full((frame.height, frame.width, 3), 30, np.uint8)
    img[g & ~p] = (0, 170, 0)
    img[p & ~g] = (0, 0, 200)
    img[g & p] = (0, 220, 220)
    for b in pred_boxes:
        c = frame.world_to_px(rect_corners(b["center"], b["size"][:2], b["yaw"]))
        cv2.polylines(img, [np.round(c * 4).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA, 2)
    return img
