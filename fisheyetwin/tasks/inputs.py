"""What a solver is allowed to see, per difficulty level.

A scene directory contains the full ground truth. Non-oracle solvers must read their inputs only
through :class:`TaskInputs`, which exposes exactly the information of the chosen level:

level 0 (calibrated + markers): images, fisheye intrinsics, K_rect, marker ids + world corners.
level 1 (calibrated, no markers): images, fisheye intrinsics, K_rect, the pose of one anchor image.
Both levels may optionally use GT label masks as a stand-in for a segmentation model
(``use_gt_masks``); solutions record this in ``meta``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..geometry.cameras import EquidistantFisheye, Pinhole


@dataclass
class TaskInputs:
    scene_dir: Path
    level: int
    image_ids: list[str]
    fisheye: dict[str, EquidistantFisheye]
    K_rect: Pinhole
    markers: list[dict] | None = None            # level 0: [{"id", "size", "corners_world"}]
    marker_dictionary: str | None = None
    anchor: dict | None = None                   # level 1: {"image_id", "R_world_to_cam", "t"}
    use_gt_masks: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, scene_dir, level: int, use_gt_masks: bool = True, anchor_image: str = "cam_000_f00"):
        scene_dir = Path(scene_dir)
        cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())["images"]
        homs = json.loads((scene_dir / "gt" / "floor_homographies.json").read_text())
        spec = json.loads((scene_dir / "scene_spec.json").read_text())
        ids = sorted(cams)
        fisheye = {k: EquidistantFisheye.from_dict(cams[k]["intrinsics"]) for k in ids}  # intrinsics only
        K_rect = Pinhole.from_dict(homs["K_rect"])  # task definition, not GT
        markers = anchor = None
        if level == 0:
            markers = [{"id": m["id"], "size": m["size"], "corners_world": m["corners_world"]} for m in spec["markers"]]
        elif level == 1:
            a = cams[anchor_image]
            anchor = {"image_id": anchor_image, "R_world_to_cam": a["R_world_to_cam"], "t": a["t"]}
        else:
            raise ValueError(f"unknown level {level}")
        return cls(scene_dir=scene_dir, level=level, image_ids=ids, fisheye=fisheye, K_rect=K_rect,
                   markers=markers, marker_dictionary=spec.get("marker_dictionary"), anchor=anchor,
                   use_gt_masks=use_gt_masks)

    def image(self, image_id: str) -> np.ndarray:
        return cv2.imread(str(self.scene_dir / "images" / f"{image_id}.png"), cv2.IMREAD_COLOR)

    def mask(self, image_id: str) -> np.ndarray:
        if not self.use_gt_masks:
            raise PermissionError("GT masks are not available at this setting")
        return cv2.imread(str(self.scene_dir / "masks" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
