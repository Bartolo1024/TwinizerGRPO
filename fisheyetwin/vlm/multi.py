"""Multi-image "floor map" episodes: map several overlapping images into one shared floor frame
(the stitching version of Task A for a VLM).

Episode: n (2-4) rectified images of one scene, each with 4 numbered floor points. Shared frame =
the camera-centric frame (geometry/ccf.py) of image 1. Camera heights are given.

Output modes
  points: {"images": [{"image": 1, "points": [{"id": 1, "x": .., "y": ..} x4]}, ... one per image]}
          every point in the SHARED frame; H_k by exact 4-point DLT per image.
  pose:   {"images": [{"image": 1, "tilt_deg": .., "roll_deg": ..},
                      {"image": k, "x": .., "y": .., "yaw_deg": .., "tilt_deg": .., "roll_deg": ..}, ...]}
          image k's foot point (x, y) and the heading of its own +X axis (yaw, CCW from shared +X) in
          the shared frame, its tilt/roll in its own CCF. H_k = G(x, y, yaw) @ H_own(tilt, roll, h_k).
Reward: mean over images of exp(-e_k / tau), e_k = mean floor error of H_k over the image's
evaluation pixels in the shared frame (capped). Metrics: per-image errors, point errors,
success@D (all points of all images within D), and the *seam error* = mean distance between the
floor positions two predicted homographies give to the same physical floor point (GT
correspondences between overlapping images): how well the mosaic stitches, independent of where
it sits in the frame.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ..geometry.ccf import ccf_pose, homography_from_pose
from ..geometry.homography import apply_homography, image_to_floor_homography, normalize_homography
from . import vlm_cfg
from .episodes import SceneEpisodes, draw_markers, select_points
from .parser import _json_objects, _num, validate as validate_single
from .reward import dlt4, jacobian_sign, mapped_errors
from .episodes import point_line_dist
from itertools import combinations

MULTI_DEFAULTS = {"n_images": [2, 4], "min_overlap": 0.15, "max_overlap": 0.85, "overlap_cell": 0.25,
                  "groups_per_scene": 20, "seam_samples": 60}


def mcfg(cfg):
    out = dict(MULTI_DEFAULTS)
    out.update((vlm_cfg(cfg).get("multi") or {}))
    return out


def rigid2(x, y, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


class SceneMultiEpisodes:
    def __init__(self, scene_dir, cfg):
        self.se = SceneEpisodes(scene_dir, cfg)
        self.vc, self.mc = self.se.vc, mcfg(cfg)
        self.frame = self.vc["frame"]
        self.K = self.se.K_rect.K
        self.info = {}
        for k in self.se.image_ids():
            cam = self.se.cams[k]
            R, t = np.array(cam["R_world_to_cam"]), np.array(cam["t"])
            C = -R.T @ t
            pose = ccf_pose(R, C, self.frame)
            H_own = image_to_floor_homography(self.K, pose["R_ccf_to_cam"], pose["t"])
            _, rmask = self.se._rectify(k)
            cands, ev = self.se.floor_pixels(rmask, H_own)
            H_w = image_to_floor_homography(self.K, R, t)
            cell = self.mc["overlap_cell"]
            cells = {tuple(c) for c in np.floor(apply_homography(H_w, ev) / cell).astype(int)}
            self.info[k] = {"R": R, "t": t, "C": C, "pose": pose, "H_own": H_own, "H_w": H_w,
                            "cands": cands, "ev": ev, "cells": cells, "rmask": rmask}

    def overlap(self, a, b):
        A, B = self.info[a]["cells"], self.info[b]["cells"]
        return len(A & B) / max(1, min(len(A), len(B)))

    def pick_group(self, rng, n):
        ids = list(self.info)
        lo, hi = self.mc["min_overlap"], self.mc["max_overlap"]
        for _ in range(200):
            group = [ids[rng.integers(len(ids))]]
            while len(group) < n:
                ok = [k for k in ids if k not in group
                      and any(self.overlap(k, g) >= lo for g in group)
                      and all(self.overlap(k, g) <= hi for g in group)]
                if not ok:
                    break
                group.append(ok[rng.integers(len(ok))])
            if len(group) == n:
                return group
        return None

    def build(self, rng, image_dir: Path | None = None, image_rel: Path | None = None, n_groups=None):
        n_lo, n_hi = self.mc["n_images"]
        eps = []
        for g in range(int(n_groups or self.mc["groups_per_scene"])):
            n = int(rng.integers(n_lo, n_hi + 1))
            group = self.pick_group(rng, n)
            if group is None:
                continue
            ep = self._episode(group, rng, g, image_dir, image_rel)
            if ep is not None:
                eps.append(ep)
        return eps

    def _episode(self, group, rng, g, image_dir, image_rel):
        vc = self.vc
        a = self.info[group[0]]
        A, o = a["pose"]["A_world_to_ccf"], a["pose"]["origin_world"]
        A2 = A[:2, :2]
        S = np.eye(3)
        S[:2, :2], S[:2, 2] = A2, -A2 @ o[:2]  # world floor -> shared (image-1 CCF) floor
        name = f"{self.se.scene_dir.name}_g{g:02d}"
        imgs = []
        for i, k in enumerate(group, start=1):
            inf = self.info[k]
            sel = select_points(inf["cands"], rng, (self.se.K_rect.width, self.se.K_rect.height),
                                float(vc["min_pair_dist_px"]), float(vc["min_line_dist_px"]))
            if sel is None:
                return None
            pts, _ = sel
            H = normalize_homography(S @ inf["H_w"], self.K)
            foot = (S @ np.array([inf["C"][0], inf["C"][1], 1.0]))[:2]
            Xk = inf["pose"]["A_world_to_ccf"][0, :2]
            yaw = math.degrees(math.atan2(*(A2 @ Xk)[::-1]))
            im = {"image": i, "image_id": k, "camera_height": float(inf["C"][2]), "points_px": pts.tolist(),
                  "gt": {"points": apply_homography(H, pts).tolist(), "H": H.tolist(),
                         "x": float(foot[0]), "y": float(foot[1]), "yaw_deg": yaw,
                         "tilt_deg": inf["pose"]["tilt_deg"], "roll_deg": inf["pose"]["roll_deg"],
                         "eval_px": np.rint(inf["ev"]).astype(int).tolist()}}
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
                rimg, _ = self.se._rectify(k)
                fn = f"{name}_img{i}.png"
                cv2.imwrite(str(image_dir / fn), draw_markers(rimg, pts, int(vc["marker_radius"])))
                im["image_path"] = str((image_rel or image_dir) / fn)
            imgs.append(im)
        return {"episode_id": name, "scene": self.se.scene_dir.name, "scene_seed": int(self.se.spec["seed"]),
                "task": "floor_map", "frame": self.frame, "hfov_deg": self.se.hfov_deg,
                "image_size": [self.se.K_rect.width, self.se.K_rect.height], "K_rect": self.K.tolist(),
                "images": imgs, "seams": self._seams(group, rng),
                "difficulty": {"n_images": len(group),
                               "min_pair_overlap": float(min(max(self.overlap(x, y) for y in group if y != x)
                                                             for x in group))}}

    def _seams(self, group, rng):
        """GT correspondences between overlapping images: [i, [u, v], j, [u, v]] (1-based image numbers)."""
        out = []
        m = int(self.mc["seam_samples"])
        for (i, ki), (j, kj) in combinations(list(enumerate(group, start=1)), 2):
            a, b = self.info[ki], self.info[kj]
            Xw = apply_homography(a["H_w"], a["ev"])
            Hinv = np.linalg.inv(b["H_w"])
            pj, w = apply_homography(Hinv, Xw, return_w=True)
            W, Ht = self.se.K_rect.width, self.se.K_rect.height
            ok = (np.sign(w) == np.sign((Hinv @ np.r_[b["H_w"] @ np.r_[W / 2, Ht / 2, 1.0]])[2])) & \
                 (pj[:, 0] >= 0) & (pj[:, 1] >= 0) & (pj[:, 0] <= W - 1) & (pj[:, 1] <= Ht - 1)
            idx = np.flatnonzero(ok)
            if len(idx):
                pi = np.rint(pj[idx]).astype(int)
                idx = idx[b["rmask"][pi[:, 1], pi[:, 0]] == 0]  # floor point visible in image j too
            if len(idx) > m:
                idx = rng.choice(idx, m, replace=False)
            out += [[i, a["ev"][q].tolist(), j, pj[q].tolist()] for q in idx]
        return out


# ------------------------------------------------------------------------------------- parse / score
def validate_multi(obj, mode, n, frame="image_up"):
    if not isinstance(obj, dict) or set(obj) != {"images"} or not isinstance(obj["images"], list):
        return None, 'need {"images": [...]}'
    if len(obj["images"]) != n:
        return None, f"need {n} image entries"
    out = {}
    for e in obj["images"]:
        if not isinstance(e, dict):
            return None, "image entry must be an object"
        i = e.get("image")
        if isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= n or i in out:
            return None, f"image numbers must be 1..{n}, each once"
        rest = {k: v for k, v in e.items() if k != "image"}
        if mode == "points":
            ans, err = validate_single(rest, "points", frame)
            if err:
                return None, f"image {i}: {err}"
            out[i] = ans
        else:
            keys = {"tilt_deg", "roll_deg"} | (set() if i == 1 else {"x", "y", "yaw_deg"})
            if set(rest) != keys:
                return None, f"image {i}: keys must be {sorted(keys)}"
            ans, err = validate_single({"tilt_deg": rest["tilt_deg"], "roll_deg": rest["roll_deg"]}, "pose", frame)
            if err:
                return None, f"image {i}: {err}"
            if i > 1:
                vals = [_num(rest[k]) for k in ("x", "y", "yaw_deg")]
                if any(v is None for v in vals) or abs(vals[0]) > 1e3 or abs(vals[1]) > 1e3:
                    return None, f"image {i}: x, y, yaw_deg must be finite numbers"
                ans.update(dict(zip(("x", "y", "yaw_deg"), vals)))
            out[i] = ans
    return {"images": [out[i] for i in range(1, n + 1)]}, None


def parse_multi(text, mode, n, frame="image_up"):
    from .parser import THINK
    info = {"has_think": False, "error": None}
    if not isinstance(text, str):
        return None, {**info, "error": "not a string"}
    if text.count("<think>") > 1 or text.count("</think>") > 1 or text.count("<think>") != text.count("</think>"):
        return None, {**info, "error": "malformed <think> block"}
    if "<think>" in text:
        m = THINK.search(text)
        if m is None or text[: m.start()].strip():
            return None, {**info, "error": "<think> block must come first"}
        info["has_think"], text = True, text[m.end():]
    objs = _json_objects(text)
    if not objs:
        return None, {**info, "error": "no JSON object"}
    ans, err = validate_multi(objs[-1][2], mode, n, frame)
    return ans, {**info, "error": err}


def image_homography(ans_i, im, ep, mode, i):
    K = np.asarray(ep["K_rect"], float)
    if mode == "pose":
        H_own = homography_from_pose(K, ans_i["tilt_deg"], ans_i["roll_deg"], im["camera_height"], ep["frame"])
        G = np.eye(3) if i == 1 else rigid2(ans_i["x"], ans_i["y"], ans_i["yaw_deg"])
        return G @ H_own, None
    P = np.asarray(ans_i["points"], float)
    for a, b in combinations(range(4), 2):
        if np.linalg.norm(P[a] - P[b]) < 0.01:
            return None, "repeated points"
    for a, b, c in combinations(range(4), 3):
        if min(point_line_dist(P[x], P[y], P[z]) for x, y, z in ((a, b, c), (b, c, a), (c, a, b))) < 0.01:
            return None, "collinear points"
    px = np.asarray(im["points_px"], float)
    H = dlt4(px, P)
    if H is None:
        return None, "singular homography"
    if np.any(jacobian_sign(H, px) != jacobian_sign(np.asarray(im["gt"]["H"]), px)):
        return None, "mirrored or folded homography"
    return H, None


def score_multi(ans, ep, mode, cfg=None):
    vc = vlm_cfg(cfg)
    cap, tau = float(vc["max_point_error"]), float(vc["tau"])
    ths = [float(x) for x in vc["success_thresholds"]]
    n = len(ep["images"])
    out = {"reward": 0.0, "format_ok": ans is not None, "degenerate": None, "image_err_m": [cap] * n,
           "mean_err_m": cap, "max_point_err_m": cap, "seam_err_m": cap,
           **{f"success@{int(round(d * 100))}cm": False for d in ths}}
    if ans is None:
        return out
    Hs, rewards, errs, perr = [], [], [], []
    for i, (a_i, im) in enumerate(zip(ans["images"], ep["images"]), start=1):
        H, why = image_homography(a_i, im, ep, mode, i)
        Hgt = np.asarray(im["gt"]["H"], float)
        px = np.asarray(im["points_px"], float)
        if H is None:  # one degenerate image: that image scores 0 (others still count)
            out["degenerate"] = f"image {i}: {why}"
            Hs.append(None)
            errs.append(cap)
            rewards.append(0.0)
            perr += [cap] * 4
            continue
        ev = np.asarray(im["gt"]["eval_px"], float).reshape(-1, 2)
        e = float(mapped_errors(H, ev, apply_homography(Hgt, ev), Hgt, cap).mean()) if len(ev) else cap
        Hs.append(H)
        errs.append(e)
        rewards.append(math.exp(-e / tau))
        gt_pts = np.asarray(im["gt"]["points"], float)
        if mode == "points":
            perr += np.minimum(np.linalg.norm(np.asarray(a_i["points"], float) - gt_pts, axis=1), cap).tolist()
        else:
            perr += mapped_errors(H, px, gt_pts, Hgt, cap).tolist()
    seam = []
    for i, pi, j, pj in ep["seams"]:
        if Hs[i - 1] is None or Hs[j - 1] is None:
            seam.append(cap)
            continue
        d = np.linalg.norm(apply_homography(Hs[i - 1], np.array([pi]))[0] - apply_homography(Hs[j - 1], np.array([pj]))[0])
        seam.append(min(d, cap) if np.isfinite(d) else cap)
    perr = np.asarray(perr)
    out.update({"reward": float(np.mean(rewards)), "image_err_m": errs, "mean_err_m": float(np.mean(errs)),
                "max_point_err_m": float(perr.max()), "seam_err_m": float(np.mean(seam)) if seam else float("nan"),
                **{f"success@{int(round(d * 100))}cm": bool(perr.max() <= d) for d in ths}})
    return out


def score_multi_completion(text, ep, mode, cfg=None):
    ans, info = parse_multi(text, mode, len(ep["images"]), ep["frame"])
    r = score_multi(ans, ep, mode, cfg)
    r["format_error"], r["has_think"] = info["error"], info["has_think"]
    return r


def multi_reference(ep, mode, kind):
    """'gt' answers, or 'nadir_stack' (every image nadir, all foot points at the origin, yaw 0)."""
    K = np.asarray(ep["K_rect"], float)
    imgs = []
    for i, im in enumerate(ep["images"], start=1):
        g = im["gt"]
        if kind == "gt":
            p = {"tilt_deg": g["tilt_deg"], "roll_deg": g["roll_deg"], "x": g["x"], "y": g["y"], "yaw_deg": g["yaw_deg"]}
        elif kind == "nadir_stack":
            p = {"tilt_deg": 0.0, "roll_deg": 0.0, "x": 0.0, "y": 0.0, "yaw_deg": 0.0}
        else:
            raise ValueError(kind)
        if mode == "pose":
            imgs.append({k: v for k, v in p.items() if i > 1 or k in ("tilt_deg", "roll_deg")})
        else:
            if kind == "gt":
                pts = g["points"]
            else:
                H = (np.eye(3) if i == 1 else rigid2(p["x"], p["y"], p["yaw_deg"])) @ homography_from_pose(
                    K, p["tilt_deg"], p["roll_deg"], im["camera_height"], ep["frame"])
                pts = apply_homography(H, np.asarray(im["points_px"], float)).tolist()
            imgs.append({"points": pts})
    return {"images": imgs}


def stitch(ep, data_root, Hs, res=0.02, extent=None):
    """Top-down mosaic of the episode's images under homographies Hs (pixel -> shared frame)."""
    pts = np.concatenate([apply_homography(np.asarray(im["gt"]["H"]), np.asarray(im["gt"]["eval_px"], float))
                          for im in ep["images"]])
    lo, hi = (pts.min(0) - 1, pts.max(0) + 1) if extent is None else extent
    Wp, Hp = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
    # shared frame: +X = image-1 up -> mosaic up; +Y = left -> mosaic left
    T = np.array([[0, -1 / res, hi[1] / res], [-1 / res, 0, hi[0] / res], [0, 0, 1]])
    Wp, Hp = Hp, Wp
    mosaic = np.zeros((Hp, Wp, 3), np.uint8)
    for im, H in zip(ep["images"], Hs):
        if H is None:
            continue
        img = cv2.imread(str(Path(data_root) / im["image_path"]))
        M = T @ np.asarray(H, float)
        warped = cv2.warpPerspective(img, M, (Wp, Hp))
        valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (Wp, Hp), flags=cv2.INTER_NEAREST) > 0
        ev = np.asarray(im["gt"]["eval_px"], float)
        fl = np.zeros(img.shape[:2], np.uint8)
        hull = cv2.convexHull(ev.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(fl, hull, 255)
        keep = valid & (cv2.warpPerspective(fl, M, (Wp, Hp), flags=cv2.INTER_NEAREST) > 0)
        empty = mosaic.sum(2) == 0
        mosaic[keep & empty] = warped[keep & empty]
        both = keep & ~empty
        mosaic[both] = (0.5 * mosaic[both] + 0.5 * warped[both]).astype(np.uint8)
    return mosaic, (lo, hi)
