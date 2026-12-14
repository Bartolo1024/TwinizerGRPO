"""Classical baseline solver (honest, not perfect).

Level 0 (calibrated + floor markers)
    rectify (2x internal resolution) -> detect ArUco markers in the rectified image and in the
    raw fisheye image (fisheye corners are mapped exactly into the rectified frame) -> planar PnP
    (IPPE + LM refinement, RANSAC when several markers) -> pose -> H. Images without markers
    borrow the pose of another frame of the same camera.
Level 1 (calibrated, no markers; one anchor image with known pose)
    SIFT on rectified images (restricted to floor pixels when GT masks are allowed) -> pairwise
    floor homographies (RANSAC) -> maximum-inlier spanning tree from the anchor, chained
    homographies upgraded to metric poses with the known K -> global refinement of all poses
    (symmetric reprojection error of matched floor points, robust loss, anchor fixed).
Floor plan (both levels)
    Box/floor/wall segmentation from GT masks (flagged in ``meta``) -> floor carving through the
    fisheye masks with the estimated poses -> robust oriented-rectangle fit.
"""

from __future__ import annotations

import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.transform import Rotation

from ..geometry.cameras import Pinhole
from ..geometry.conventions import nearest_rotation
from ..geometry.homography import (apply_homography, floor_to_image_homography, image_to_floor_homography,
                                   normalize_homography, pose_from_floor_homography)
from ..geometry.rectify import rectify_image, rectify_maps
from ..scene.sampler import LABEL_INVALID
from ..tasks.inputs import TaskInputs
from .floorplan_methods import run_methods


def camera_of(image_id: str) -> str:
    return image_id.split("_f")[0]


class BaselineSolver:
    name = "baseline"

    def __init__(self, cfg: dict, level: int | None = None, verbose: bool = False):
        self.cfg = cfg
        self.bc = dict(cfg["baseline"])
        if level is not None:
            self.bc["level"] = int(level)
        self.verbose = verbose
        self.log = []

    def _p(self, msg):
        self.log.append(msg)
        if self.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------------ entry point
    def solve(self, scene_dir) -> dict:
        t0 = time.time()
        level = int(self.bc["level"])
        inp = TaskInputs.load(scene_dir, level, use_gt_masks=self.bc["use_gt_masks"],
                              anchor_image=self.bc.get("anchor_image", "cam_000_f00"))
        if level == 0:
            poses, info = self.poses_level0(inp)
        else:
            poses, info = self.poses_level1(inp)
        K = inp.K_rect.K
        homs = {k: image_to_floor_homography(K, R, t).tolist() for k, (R, t) in poses.items()}
        t1 = time.time()
        boxes = self.floorplan(inp, poses) if inp.use_gt_masks else []
        info["floorplan_seconds"] = time.time() - t1
        info["total_seconds"] = time.time() - t0
        return {"homographies": homs, "floorplan": {"boxes": boxes},
                "meta": {"solver": "baseline", "level": level, "uses_gt_masks": inp.use_gt_masks,
                         "note": "segmentation taken from GT masks" if inp.use_gt_masks else "", **info}}

    # ------------------------------------------------------------------ level 0
    def detect_markers(self, inp: TaskInputs, k: str, K2: Pinhole):
        """Return {marker_id: (4, 2) corners in K_rect pixel coordinates}."""
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, inp.marker_dictionary))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, params)
        fe = inp.fisheye[k]
        img = inp.image(k)
        known = {m["id"] for m in inp.markers}
        out = {}
        s = K2.width / inp.K_rect.width
        # 1) rectified (higher internal resolution)
        rimg = rectify_image(img, fe, K2, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(rimg, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in known:
                    out[int(i)] = (c.reshape(4, 2) + 0.5) / s - 0.5  # K2 px -> K_rect px
        # 2) raw fisheye (catches markers outside the rectified field of view)
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                i = int(i)
                if i in known and i not in out:
                    rays, ok = fe.unproject(c.reshape(4, 2).astype(float))
                    if ok.all() and (rays[:, 2] > 0.05).all():
                        uv = rays[:, :2] / rays[:, 2:3]
                        out[i] = uv * [inp.K_rect.fx, inp.K_rect.fy] + [inp.K_rect.cx, inp.K_rect.cy]
        return out

    def poses_level0(self, inp: TaskInputs):
        K2 = inp.K_rect.scaled(float(self.bc.get("rect_scale", 2.0)))
        K = inp.K_rect.K
        mk = {m["id"]: np.array(m["corners_world"]) for m in inp.markers}
        poses, n_markers, reproj = {}, {}, {}
        for k in inp.image_ids:
            dets = self.detect_markers(inp, k, K2)
            n_markers[k] = len(dets)
            if not dets:
                continue
            img_pts = np.concatenate([dets[i] for i in sorted(dets)]).astype(np.float64)
            obj = np.concatenate([np.column_stack([mk[i], np.zeros(4)]) for i in sorted(dets)]).astype(np.float64)
            # hypotheses: IPPE on each single marker (+ SQPNP on all); keep the one with most inliers
            hyps = []
            for m in range(len(dets)):
                ok, rv, tv = cv2.solvePnP(obj[4 * m:4 * m + 4], img_pts[4 * m:4 * m + 4], K, None,
                                          flags=cv2.SOLVEPNP_IPPE)
                if ok:
                    hyps.append((rv, tv))
            if len(dets) > 1:
                ok, rv, tv = cv2.solvePnP(obj, img_pts, K, None, flags=cv2.SOLVEPNP_SQPNP)
                if ok:
                    hyps.append((rv, tv))
            best = None
            for rv, tv in hyps:
                proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
                e = np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)
                inl_h = np.nonzero(e < 4.0)[0]
                score = (len(inl_h), -e[inl_h].mean() if len(inl_h) else 0)
                if best is None or score > best[0]:
                    best = (score, rv, tv, inl_h)
            if best is None or len(best[3]) < 4:
                continue
            _, rvec, tvec, inl = best
            rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img_pts[inl], K, None, rvec, tvec)
            proj, _ = cv2.projectPoints(obj[inl], rvec, tvec, K, None)
            reproj[k] = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts[inl], axis=1).mean())
            R = cv2.Rodrigues(rvec)[0]
            if (-R.T @ tvec.ravel())[2] <= 0:
                continue
            poses[k] = (R, tvec.ravel())
        # fallback: borrow a pose from another frame of the same camera
        fallback = []
        for k in inp.image_ids:
            if k in poses:
                continue
            sib = [s for s in inp.image_ids if camera_of(s) == camera_of(k) and s in poses]
            if sib:
                best = max(sib, key=lambda s: n_markers.get(s, 0))
                poses[k] = poses[best]
                fallback.append(k)
        missing = [k for k in inp.image_ids if k not in poses]
        self._p(f"[baseline L0] markers/img mean {np.mean(list(n_markers.values())):.1f}, "
                f"no-marker frames {sum(v == 0 for v in n_markers.values())}, fallback {len(fallback)}, "
                f"missing {len(missing)}, reproj {np.mean(list(reproj.values())):.2f}px")
        return poses, {"n_markers_per_image": n_markers, "fallback_images": fallback, "missing_images": missing,
                       "mean_reprojection_px": float(np.mean(list(reproj.values()))) if reproj else None}

    # ------------------------------------------------------------------ level 1
    def _features(self, inp: TaskInputs, K1: Pinhole):
        sift = cv2.SIFT_create(nfeatures=int(self.bc.get("max_features", 3000)))
        feats = {}
        fe0 = inp.fisheye[inp.image_ids[0]]
        map_x, map_y, valid = rectify_maps(fe0, K1)
        s = K1.width / inp.K_rect.width
        for k in inp.image_ids:
            img = cv2.remap(inp.image(k), map_x, map_y, cv2.INTER_LINEAR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            m = valid.astype(np.uint8) * 255
            if inp.use_gt_masks:
                lab = cv2.remap(inp.mask(k), map_x, map_y, cv2.INTER_NEAREST, borderValue=LABEL_INVALID)
                m &= cv2.erode((lab == 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
            kp, des = sift.detectAndCompute(gray, m)
            pts = np.array([p.pt for p in kp], np.float64).reshape(-1, 2)
            feats[k] = ((pts + 0.5) / s - 0.5, des)  # -> K_rect pixel coordinates
        return feats

    def _match_pairs(self, feats, ids):
        flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
        pairs = {}
        for a, b in combinations(ids, 2):
            pa, da = feats[a]
            pb, db = feats[b]
            if da is None or db is None or len(da) < 20 or len(db) < 20:
                continue
            knn = flann.knnMatch(da, db, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < 25:
                continue
            A = pa[[m.queryIdx for m in good]]
            B = pb[[m.trainIdx for m in good]]
            H, inl = cv2.findHomography(A, B, cv2.USAC_MAGSAC, 2.0, maxIters=5000, confidence=0.999)
            if H is None or not np.all(np.isfinite(H)) or np.linalg.cond(H) > 1e8:
                continue  # degenerate estimate (a real floor-to-floor homography is well conditioned)
            inl = inl.ravel().astype(bool)
            if inl.sum() >= int(self.bc.get("min_inliers", 30)):
                pairs[(a, b)] = {"H_ab": H, "A": A[inl], "B": B[inl]}
        return pairs

    def poses_level1(self, inp: TaskInputs):
        K1 = inp.K_rect.scaled(float(self.bc.get("feature_scale", 1.5)))
        K = inp.K_rect.K
        ids = inp.image_ids
        t0 = time.time()
        feats = self._features(inp, K1)
        t1 = time.time()
        pairs = self._match_pairs(feats, ids)
        t2 = time.time()
        self._p(f"[baseline L1] features {t1 - t0:.1f}s, matching {t2 - t1:.1f}s, {len(pairs)} good pairs")
        idx = {k: i for i, k in enumerate(ids)}
        n = len(ids)
        W = lil_matrix((n, n))
        for (a, b), p in pairs.items():
            W[idx[a], idx[b]] = 1.0 / len(p["A"])  # MST on inverse inlier count
        mst = minimum_spanning_tree(W.tocsr()).tocoo()
        adj = {i: [] for i in range(n)}
        for i, j in zip(mst.row, mst.col):
            adj[i].append(j)
            adj[j].append(i)
        anchor = inp.anchor["image_id"]
        Ra, ta = np.array(inp.anchor["R_world_to_cam"]), np.array(inp.anchor["t"])
        # H_img_to_floor for the anchor; chain H_floor_b = H_floor_a @ H_ab^-1  (H_ab: a px -> b px)
        Hf = {anchor: image_to_floor_homography(K, Ra, ta)}
        poses = {anchor: (Ra, ta)}
        stack = [idx[anchor]]
        seen = {idx[anchor]}
        while stack:
            i = stack.pop()
            for j in adj[i]:
                if j in seen:
                    continue
                a, b = ids[i], ids[j]
                if (a, b) in pairs:
                    H_ab = pairs[(a, b)]["H_ab"]
                else:
                    H_ab = np.linalg.inv(pairs[(b, a)]["H_ab"])
                try:
                    Hb = normalize_homography(Hf[a] @ np.linalg.inv(H_ab), K)
                    R, t = pose_from_floor_homography(Hb, K)  # metric upgrade with known K
                except np.linalg.LinAlgError:
                    continue
                poses[b] = (R, t)
                Hf[b] = image_to_floor_homography(K, R, t)
                seen.add(j)
                stack.append(j)
        unreached = [k for k in ids if k not in poses]
        info = {"n_pairs": len(pairs), "unreached_images": unreached, "feature_seconds": t1 - t0,
                "matching_seconds": t2 - t1}
        if self.bc.get("refine", True) and len(poses) > 1:
            t3 = time.time()
            poses, rinfo = self._refine(poses, pairs, K, anchor)
            info.update(rinfo)
            info["refine_seconds"] = time.time() - t3
        self._p(f"[baseline L1] reached {len(poses)}/{n} images; {info.get('refine_summary', '')}")
        return poses, info

    def _refine(self, poses, pairs, K, anchor, max_pts_per_pair=150):
        """Joint pose refinement: symmetric reprojection error of matched floor points
        (pixel in a -> floor via pose a -> pixel in b, and back). Anchor pose fixed."""
        all_ids = sorted(poses)
        gidx = {k: i for i, k in enumerate(all_ids)}
        free_ids = [k for k in all_ids if k != anchor]
        rng = np.random.default_rng(0)
        IA, IB, PA, PB = [], [], [], []
        for (a, b), p in pairs.items():
            if a not in poses or b not in poses:
                continue
            m = len(p["A"])
            sel = rng.choice(m, min(m, max_pts_per_pair), replace=False)
            IA.append(np.full(len(sel), gidx[a]))
            IB.append(np.full(len(sel), gidx[b]))
            PA.append(p["A"][sel])
            PB.append(p["B"][sel])
        IA, IB = np.concatenate(IA), np.concatenate(IB)
        PA = np.column_stack([np.concatenate(PA), np.ones(len(IA))])
        PB = np.column_stack([np.concatenate(PB), np.ones(len(IA))])
        x0 = np.concatenate([np.r_[Rotation.from_matrix(poses[k][0]).as_rotvec(), -poses[k][0].T @ poses[k][1]]
                             for k in free_ids])
        Ra, ta = poses[anchor]
        ia_anchor = gidx[anchor]

        def all_G(x):
            X = x.reshape(-1, 6)
            Rs = np.empty((len(all_ids), 3, 3))
            ts = np.empty((len(all_ids), 3))
            fi = [gidx[k] for k in free_ids]
            Rs[fi] = Rotation.from_rotvec(X[:, :3]).as_matrix()
            ts[fi] = -np.einsum("nij,nj->ni", Rs[fi], X[:, 3:])
            Rs[ia_anchor], ts[ia_anchor] = Ra, ta
            G = K[None] @ np.concatenate([Rs[:, :, :2], ts[:, :, None]], axis=2)
            return G, np.linalg.inv(G)

        def resid(x):
            G, Gi = all_G(x)
            qb = np.einsum("nij,nj->ni", G[IB], np.einsum("nij,nj->ni", Gi[IA], PA))
            qa = np.einsum("nij,nj->ni", G[IA], np.einsum("nij,nj->ni", Gi[IB], PB))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.concatenate([(qb[:, :2] / qb[:, 2:] - PB[:, :2]).ravel(),
                                    (qa[:, :2] / qa[:, 2:] - PA[:, :2]).ravel()])
            return np.where(np.isfinite(r), r, 1e3)

        n = len(IA)
        S = lil_matrix((4 * n, len(x0)), dtype=np.int8)
        fpos = {gidx[k]: i for i, k in enumerate(free_ids)}
        for block in (0, 1):
            for col_img in (IA, IB):
                for img_i in np.unique(col_img):
                    if img_i == ia_anchor:
                        continue
                    rows = np.nonzero(col_img == img_i)[0]
                    c = fpos[img_i] * 6
                    for d in (0, 1):
                        rr = block * 2 * n + 2 * rows + d
                        for cc in range(c, c + 6):
                            S[rr, cc] = 1
        r0 = resid(x0)
        res = least_squares(resid, x0, jac_sparsity=S.tocsr(), loss="huber", f_scale=2.0, x_scale="jac",
                            max_nfev=int(self.bc.get("refine_max_nfev", 60)), method="trf")
        G, _ = all_G(res.x)
        out = {anchor: (Ra, ta)}
        X = res.x.reshape(-1, 6)
        for i, k in enumerate(free_ids):
            R = Rotation.from_rotvec(X[i, :3]).as_matrix()
            out[k] = (R, -R @ X[i, 3:])
        med0, med1 = float(np.median(np.abs(r0))), float(np.median(np.abs(res.fun)))
        return out, {"refine_summary": f"refined: median |residual| {med0:.2f}px -> {med1:.2f}px "
                                       f"({len(pairs)} pairs, {n} matches, {res.nfev} evals)",
                     "refine_median_residual_px": [med0, med1]}

    # ------------------------------------------------------------------ floor plan
    def floorplan(self, inp: TaskInputs, poses: dict) -> list[dict]:
        """Footprints from GT masks + estimated poses; method = baseline.floorplan_method
        (carving | contact | combined | majority, see solvers/floorplan_methods.py)."""
        method = self.bc.get("floorplan_method", "combined")
        ids = [k for k in inp.image_ids if k in poses]
        carve_kw = {"res": float(self.bc.get("grid_resolution", 0.04)),
                    "free_min_votes": int(self.bc.get("free_min_votes", 2)),
                    "free_ratio": float(self.bc.get("free_ratio", 0.15)),
                    "wall_min_votes": int(self.bc.get("wall_min_votes", 2)),
                    "erode_floor": int(self.bc.get("erode_floor", 1))}
        res = run_methods({k: inp.fisheye[k] for k in ids}, {k: poses[k] for k in ids},
                          {k: inp.mask(k) for k in ids}, methods=(method,), carve_kw=carve_kw)
        return res[method]
