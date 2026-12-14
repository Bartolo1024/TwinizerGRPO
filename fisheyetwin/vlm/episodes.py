"""Episode construction for the single-image "floor points" task.

One episode = one rectified image (the task's virtual pinhole, same pose as the fisheye camera)
with 4 numbered markers drawn on visible floor. Ground truth lives in the camera-centric floor
frame (geometry/ccf.py): the 4 points' floor coordinates, the camera's tilt/roll, the GT
rectified-pixel -> CCF homography and a grid of evaluation pixels on visible floor.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from ..geometry.cameras import EquidistantFisheye, Pinhole, pixel_grid
from ..geometry.ccf import ccf_pose
from ..geometry.homography import apply_homography, image_to_floor_homography
from ..geometry.rectify import rectify_maps
from ..scene.sampler import LABEL_FLOOR, LABEL_INVALID
from . import vlm_cfg

# floor_texture_id -> appearance class (blender_scripts/build_scene.py: floor_material)
TEXTURE_CLASS = {0: "plain", 1: "tiled", 2: "plain", 3: "patterned", 4: "checker", 5: "plain"}
TEXTURE_NAME = {0: "concrete", 1: "square tiles", 2: "green epoxy", 3: "wood planks", 4: "checkerboard",
                5: "dark asphalt"}
TILT_BINS = ((0, 5, "0-5"), (5, 15, "5-15"), (15, 90, "15+"))
HEIGHT_BINS = ((0, 3.5, "<3.5"), (3.5, 5.0, "3.5-5"), (5.0, 99, ">=5"))
CLUTTER_BINS = ((0, 0.10, "low"), (0.10, 0.25, "mid"), (0.25, 1.01, "high"))


def _bin(v, bins):
    for lo, hi, name in bins:
        if lo <= v < hi:
            return name
    return bins[-1][2]


def point_line_dist(a, b, c) -> float:
    """Distance of c from the line through a, b."""
    d = b - a
    n = np.linalg.norm(d)
    return float(abs(d[0] * (c[1] - a[1]) - d[1] * (c[0] - a[0])) / n) if n > 0 else float(np.linalg.norm(c - a))


def spread_ok(pts: np.ndarray, min_pair: float, min_line: float) -> bool:
    """All pairwise distances >= min_pair and no point within min_line of a line through two others."""
    for i, j in combinations(range(len(pts)), 2):
        if np.linalg.norm(pts[i] - pts[j]) < min_pair:
            return False
    for i, j, k in combinations(range(len(pts)), 3):
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            if point_line_dist(pts[a], pts[b], pts[c]) < min_line:
                return False
    return True


def select_points(cands: np.ndarray, rng: np.random.Generator, size: tuple[int, int], min_pair: float,
                  min_line: float, tries: int = 400) -> tuple[np.ndarray, bool] | None:
    """4 well-spread candidate pixels, one per image quadrant when possible.

    Returns (pts (4, 2) in random id order, one_per_quadrant) or None."""
    if len(cands) < 4:
        return None
    W, H = size
    q = (cands[:, 0] >= W / 2).astype(int) + 2 * (cands[:, 1] >= H / 2).astype(int)
    groups = [np.flatnonzero(q == k) for k in range(4)]
    full = all(len(g) for g in groups)
    for strict in ((True, False) if full else (False,)):
        for _ in range(tries):
            if strict:
                idx = [rng.choice(g) for g in groups]
            else:
                idx = rng.choice(len(cands), 4, replace=False)
            pts = cands[np.asarray(idx)].astype(float)
            if spread_ok(pts, min_pair, min_line):
                one_per_q = len({int(v) for v in q[np.asarray(idx)]}) == 4
                return pts[rng.permutation(4)], one_per_q
    return None


def draw_markers(img: np.ndarray, pts: np.ndarray, radius: int) -> np.ndarray:
    """Numbered discs (yellow, black rim + digit), fixed radius; the point is the disc centre."""
    out = img.copy()
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, radius / 22.0 * 1.0, 2
    for i, (u, v) in enumerate(pts, start=1):
        c = (int(round(u)), int(round(v)))
        cv2.circle(out, c, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, c, radius, (0, 230, 255), -1, cv2.LINE_AA)
        txt = str(i)
        (tw, tht), _ = cv2.getTextSize(txt, font, scale, th)
        cv2.putText(out, txt, (c[0] - tw // 2, c[1] + tht // 2), font, scale, (0, 0, 0), th, cv2.LINE_AA)
    return out


class SceneEpisodes:
    """Builds episodes for the images of one rendered scene."""

    def __init__(self, scene_dir, cfg: dict):
        self.scene_dir = Path(scene_dir)
        self.vc = vlm_cfg(cfg)
        self.cams = json.loads((self.scene_dir / "gt" / "cameras.json").read_text())["images"]
        homs = json.loads((self.scene_dir / "gt" / "floor_homographies.json").read_text())
        self.spec = json.loads((self.scene_dir / "scene_spec.json").read_text())
        self.K_rect = Pinhole.from_dict(homs["K_rect"])
        self.hfov_deg = float(np.degrees(2 * np.arctan(self.K_rect.width / 2 / self.K_rect.fx)))
        self._maps = {}

    def _rectify(self, image_id: str):
        fe = EquidistantFisheye.from_dict(self.cams[image_id]["intrinsics"])
        key = (fe.width, fe.height, fe.fx, fe.cx, fe.cy)
        if key not in self._maps:
            self._maps[key] = rectify_maps(fe, self.K_rect)
        mx, my, valid = self._maps[key]
        img = cv2.imread(str(self.scene_dir / "images" / f"{image_id}.png"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.scene_dir / "masks" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
        rimg = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rmask = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=LABEL_INVALID)
        rimg[~valid] = 0
        rmask[~valid] = LABEL_INVALID
        return rimg, rmask

    def image_ids(self) -> list[str]:
        frames = set(int(f) for f in self.vc["frames"])
        return sorted(k for k, c in self.cams.items() if int(k.rsplit("_f", 1)[1]) in frames)

    def build(self, image_id: str, rng: np.random.Generator, n: int | None = None,
              image_dir: Path | None = None, image_rel: Path | None = None) -> list[dict]:
        vc = self.vc
        n = int(vc["episodes_per_image"] if n is None else n)
        cam = self.cams[image_id]
        R, t = np.array(cam["R_world_to_cam"]), np.array(cam["t"])
        C = -R.T @ t
        frame = vc["frame"]
        tilt_total = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))
        if frame == "forward" and tilt_total < float(vc["min_tilt_forward_deg"]):
            return []
        pose = ccf_pose(R, C, frame)
        K = self.K_rect.K
        H = image_to_floor_homography(K, pose["R_ccf_to_cam"], pose["t"])
        rimg, rmask = self._rectify(image_id)
        Wd, Ht = self.K_rect.width, self.K_rect.height
        cands, ev = self.floor_pixels(rmask, H)
        diff = self._difficulty(R, t, rmask, tilt_total, float(C[2]))
        eps = []
        for j in range(n):
            sel = select_points(cands, rng, (Wd, Ht), float(vc["min_pair_dist_px"]), float(vc["min_line_dist_px"]))
            if sel is None:
                break
            pts, one_q = sel
            ep_id = f"{self.scene_dir.name}_{image_id}_e{j}"
            ep = {
                "episode_id": ep_id, "scene": self.scene_dir.name, "scene_seed": int(self.spec["seed"]),
                "image_id": image_id, "frame": frame, "camera_height": float(C[2]),
                "hfov_deg": self.hfov_deg, "image_size": [Wd, Ht], "K_rect": K.tolist(),
                "points_px": pts.tolist(),
                "gt": {"points_ccf": apply_homography(H, pts).tolist(), "tilt_deg": pose["tilt_deg"],
                       "roll_deg": pose["roll_deg"], "H": H.tolist(),
                       "eval_px": np.rint(ev).astype(int).tolist()},
                "difficulty": {**diff["bins"], "one_per_quadrant": bool(one_q)},
                "difficulty_values": diff["values"],
            }
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(image_dir / f"{ep_id}.png"), draw_markers(rimg, pts, int(vc["marker_radius"])))
                ep["image"] = str((image_rel or image_dir) / f"{ep_id}.png")
            eps.append(ep)
        return eps

    def floor_pixels(self, rmask: np.ndarray, H_ccf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(marker candidate pixels, evaluation pixels) of one rectified image.

        Candidates: floor pixels >= (radius + rim + clearance) from any non-floor pixel / border;
        evaluation: ``eval_step`` grid on visible floor. Both within ``max_point_range`` m of the
        camera foot point (H_ccf: pixel -> the image's own CCF)."""
        vc = self.vc
        Wd, Ht = self.K_rect.width, self.K_rect.height
        floor = rmask == LABEL_FLOOR
        rng_max = float(vc["max_point_range"])

        def in_range(px):
            xy, w = apply_homography(H_ccf, px, return_w=True)
            return (w > 0) & np.all(np.isfinite(xy), 1) & (np.linalg.norm(xy, axis=1) <= rng_max)

        pad = np.zeros((Ht + 2, Wd + 2), np.uint8)
        pad[1:-1, 1:-1] = floor
        dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        clear = int(vc["marker_radius"]) + 2 + int(vc["edge_clearance_px"])
        vv, uu = np.nonzero(dist >= clear)
        cands = np.stack([uu, vv], 1)[::7]  # subsample for speed
        cands = cands[in_range(cands)]
        step = int(vc["eval_step"])
        grid = pixel_grid(Wd, Ht, step=step, offset=step / 2 - 0.5)
        gi = np.rint(grid).astype(int)
        ev = grid[floor[gi[:, 1], gi[:, 0]]]
        return cands, ev[in_range(ev)]

    def _difficulty(self, R, t, rmask, tilt_total, height) -> dict:
        K = self.K_rect.K
        valid = rmask != LABEL_INVALID
        box_frac = float(((rmask >= 2) & valid).sum() / max(1, valid.sum()))
        n_mark = 0
        for m in self.spec.get("markers", []):
            Xc = R @ np.array([m["center"][0], m["center"][1], 0.0]) + t
            if Xc[2] <= 0:
                continue
            u, v = (K @ Xc)[:2] / Xc[2]
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < rmask.shape[1] and 0 <= vi < rmask.shape[0] and rmask[vi, ui] == LABEL_FLOOR:
                n_mark += 1
        tex = int(self.spec["floor_texture_id"])
        tex_cls = TEXTURE_CLASS.get(tex, "other")
        grid = tex_cls in ("tiled", "checker")
        struct = "markers+grid" if n_mark and grid else "markers" if n_mark else "grid" if grid else "none"
        return {
            "bins": {"tilt": _bin(tilt_total, TILT_BINS), "height": _bin(height, HEIGHT_BINS),
                     "texture": tex_cls, "structure": struct, "clutter": _bin(box_frac, CLUTTER_BINS)},
            "values": {"tilt_total_deg": tilt_total, "height_m": height, "floor_texture_id": tex,
                       "floor_texture": TEXTURE_NAME.get(tex, str(tex)), "markers_visible": n_mark,
                       "box_pixel_frac": box_frac},
        }
