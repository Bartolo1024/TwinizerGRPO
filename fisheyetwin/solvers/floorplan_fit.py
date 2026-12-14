"""Floor-plan reconstruction building blocks shared by the oracle and the baseline.

* :func:`boxes_from_points` - oriented rectangles from per-instance 3D surface points (depth).
* :func:`carve_floorplan` - multi-view "floor carving": every floor cell is projected into each
  rectified view through the view's floor homography; cells that are seen as floor by enough
  views are free, cells that are consistently covered by box pixels are occupied. Occupied
  connected components are fitted with minimum-area rectangles.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.homography import apply_homography
from ..geometry.shapes import rect_corners
from ..gt.floorplan import RasterFrame


def rect_from_xy(xy: np.ndarray, pad: float = 0.0) -> dict:
    (cx, cy), (w, l), ang = cv2.minAreaRect(np.asarray(xy, np.float32).reshape(-1, 1, 2))
    return {"center": [float(cx), float(cy)], "size": [float(w) + pad, float(l) + pad], "yaw": float(np.deg2rad(ang))}


def rect_from_cells_robust(xy: np.ndarray, res: float, profile_frac: float = 0.6) -> dict:
    """Oriented rectangle from occupied cell centres, robust to attached wedges/pockets.

    yaw = dominant orientation (mod 90 deg) of the component boundary; the extent along each
    rectangle axis is where the cross-section length is >= ``profile_frac`` x its robust maximum.
    """
    xy = np.asarray(xy, float)
    lo = xy.min(0) - 2 * res
    ij = np.rint((xy - lo) / res).astype(int)
    m = np.zeros((ij[:, 1].max() + 3, ij[:, 0].max() + 3), np.float32)
    m[ij[:, 1], ij[:, 0]] = 1.0
    gx = cv2.Sobel(cv2.GaussianBlur(m, (5, 5), 1.0), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(m, (5, 5), 1.0), cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy).ravel()
    ang = np.arctan2(gy, gx).ravel()
    # orientation mod 90 deg via the 4-fold angle (circular mean)
    z = (mag * np.exp(4j * ang)).sum()
    yaw = float(np.angle(z) / 4)
    c, s_ = np.cos(yaw), np.sin(yaw)
    a = xy @ np.array([c, s_])
    b = xy @ np.array([-s_, c])

    def extent(v):
        bins = np.round((v - v.min()) / res).astype(int)
        cnt = np.bincount(bins)
        ref = np.percentile(cnt[cnt > 0], 90)
        keep = np.nonzero(cnt >= profile_frac * ref)[0]
        return v.min() + keep[0] * res - res / 2, v.min() + keep[-1] * res + res / 2

    a0, a1 = extent(a)
    b0, b1 = extent(b)
    am, bm = (a0 + a1) / 2, (b0 + b1) / 2
    center = am * np.array([c, s_]) + bm * np.array([-s_, c])
    return {"center": [float(center[0]), float(center[1])], "size": [float(a1 - a0), float(b1 - b0)], "yaw": yaw}


def boxes_from_points(points_by_label: dict[int, np.ndarray], min_points: int = 30) -> list[dict]:
    boxes = []
    for lab, P in sorted(points_by_label.items()):
        if len(P) < min_points:
            continue
        b = rect_from_xy(P[:, :2])
        b["height"] = float(np.percentile(P[:, 2], 99.9))
        b["source_label"] = int(lab)
        boxes.append(b)
    return boxes


def homography_view(H: np.ndarray, labels: np.ndarray) -> dict:
    """Carving view through a rectified image and its image->floor homography."""
    G = np.linalg.inv(H)

    def project(xy):
        uv, w = apply_homography(G, xy, return_w=True)
        return uv, w > 0

    return {"project": project, "labels": labels, "H": H}


def fisheye_view(fisheye, R: np.ndarray, t: np.ndarray, labels: np.ndarray, H: np.ndarray | None = None) -> dict:
    """Carving view through the original fisheye image (pose e.g. from pose_from_floor_homography)."""

    def project(xy):
        P = np.column_stack([xy, np.zeros(len(xy))])
        return fisheye.project(P @ R.T + t)

    v = {"project": project, "labels": labels}
    if H is not None:
        v["H"] = H
    return v


def carve_floorplan(views: list[dict], res: float = 0.04, bounds: tuple | None = None,
                    free_min_votes: int = 1, free_ratio: float = 0.0, min_box_votes: int = 2,
                    wall_min_votes: int = 1, min_area: float = 0.08, fit: str = "robust",
                    rule: str = "carve", force_free=None, return_grids: bool = False):
    """Floor carving.

    views: list of {"project": f(cells (N, 2) floor XY) -> (uv (N, 2), ok (N,)),
                    "labels": (h, w) uint8 with 0 = floor, 1 = box, 2 = wall, other = ignore,
                    "H": optional image->floor homography (only used to derive default bounds)}
           see :func:`homography_view` and :func:`fisheye_view`.
    A cell is *free* if at least ``max(free_min_votes, free_ratio * n_obs)`` views see floor
    there (pure carving: 1 and 0; raise both to tolerate pose/segmentation noise). It is
    *outside the room* if ``wall_min_votes`` views see a wall there (from inside a room a wall can
    only hide floor that lies behind it). Otherwise it is occupied if >= ``min_box_votes`` views
    see a box there.
    bounds: (x0, y0, x1, y1); default = extent of all floor-labelled pixels.
    rule: "carve" (above) or "majority" (naive mask projection: occupied if box votes >= floor
          votes; sensitive to height parallax, used for diagnosis only).
    force_free: optional f(cells (N, 2)) -> bool, cells forced free (diagnostic oracles).
    """
    if bounds is None:
        pts = []
        for v in views:
            if "H" not in v:
                continue
            ys, xs = np.nonzero(v["labels"][::8, ::8] == 0)
            if len(xs):
                f = apply_homography(v["H"], np.stack([xs * 8, ys * 8], 1).astype(float))
                pts.append(f[np.all(np.isfinite(f), 1)])
        P = np.concatenate(pts)
        lo, hi = np.percentile(P, 0.5, axis=0) - 0.5, np.percentile(P, 99.5, axis=0) + 0.5
        bounds = (lo[0], lo[1], hi[0], hi[1])
    frame = RasterFrame(*bounds, res)
    cells = frame.cell_centers().reshape(-1, 2)
    free = np.zeros(len(cells), np.int32)
    occ = np.zeros(len(cells), np.int32)
    wall = np.zeros(len(cells), np.int32)
    for v in views:
        uv, ok = v["project"](cells)
        lab = v["labels"]
        h, wd = lab.shape
        ui, vi = np.rint(uv[:, 0]), np.rint(uv[:, 1])
        ok = ok & np.isfinite(ui) & np.isfinite(vi) & (ui >= 0) & (vi >= 0) & (ui < wd) & (vi < h)
        l = np.full(len(cells), 255, np.uint8)
        l[ok] = lab[vi[ok].astype(int), ui[ok].astype(int)]
        free += l == 0
        occ += l == 1
        wall += l == 2
    tot = free + occ
    if rule == "majority":
        occupied = (occ >= min_box_votes) & (occ >= free) & (wall < wall_min_votes)
    else:
        is_free = free >= np.maximum(free_min_votes, free_ratio * tot)
        occupied = (occ >= min_box_votes) & ~is_free & (wall < wall_min_votes)
    if force_free is not None:
        occupied &= ~force_free(cells)
    grid = occupied.reshape(frame.height, frame.width).astype(np.uint8)
    grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp = cv2.connectedComponents(grid, connectivity=4)
    boxes = []
    for i in range(1, n):
        ys, xs = np.nonzero(comp == i)
        if len(xs) * res * res < min_area:
            continue
        xy = frame.px_to_world(np.stack([xs, ys], 1).astype(float))
        if fit == "robust":
            boxes.append(rect_from_cells_robust(xy, res))
        else:
            boxes.append(rect_from_xy(xy, pad=res))  # cell centres -> cell extents
    if return_grids:
        return boxes, {"frame": frame, "free": free.reshape(frame.height, frame.width),
                       "occ": occ.reshape(frame.height, frame.width), "occupied": grid}
    return boxes


# ---------------------------------------------------------------------------- contact edges
def floor_hits(fisheye, R: np.ndarray, t: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intersect the rays of pixels ``uv`` with the floor Z = 0. Returns (XY (N, 2), valid (N,))."""
    rays, ok = fisheye.unproject(uv)
    d = rays @ R  # camera -> world directions
    C = -R.T @ t
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -C[2] / d[:, 2]
    ok = ok & (d[:, 2] < -1e-6) & np.isfinite(s)
    X = C[None, :2] + s[:, None] * d[:, :2]
    return X, ok


def contact_points(fisheye, R: np.ndarray, t: np.ndarray, labels: np.ndarray,
                   max_step: float = 0.04, min_cos: float = 0.5, radial_frac: float = 0.0) -> np.ndarray:
    """Floor points on box/floor *contact* edges seen in one view.

    labels: 0 floor, 1 box, other ignore (not eroded). For each 4-neighbour pair (q box, p floor),
    both rays are intersected with Z = 0 (X_q, X_p). The pair is a contact edge (base of a box
    face) if going *up* from the floor point X_p - i.e. the image direction of a short vertical
    segment at X_p - points into the box: cos(up_image, smoothed box-mask gradient) >= ``min_cos``.
    This rejects occlusion edges (the box is *below* the floor pixel in that sense) and vertical
    silhouettes (gradient perpendicular to the vertical). Pairs whose floor footprint
    |X_q - X_p| exceeds ``max_step`` m (grazing views) are dropped. Returns (M, 2) midpoints.
    """
    C = -R.T @ t
    box = labels == 1
    flo = labels == 0
    sm = cv2.GaussianBlur(box.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    out = []
    for dv, du in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        q = box & np.roll(flo, (-dv, -du), axis=(0, 1))
        if du == 1:
            q[:, -1] = False
        elif du == -1:
            q[:, 0] = False
        elif dv == 1:
            q[-1, :] = False
        else:
            q[0, :] = False
        vq, uq = np.nonzero(q)
        if not len(vq):
            continue
        Xq, okq = floor_hits(fisheye, R, t, np.stack([uq, vq], 1).astype(float))
        Xp, okp = floor_hits(fisheye, R, t, np.stack([uq + du, vq + dv], 1).astype(float))
        sep = np.linalg.norm(Xq - Xp, axis=1)
        # image direction of "up" at X_p: project X_p and X_p + 5 cm vertical
        P0 = np.column_stack([Xp, np.zeros(len(Xp))])
        P1 = P0 + np.array([0.0, 0.0, 0.05])
        u0, ok0 = fisheye.project(P0 @ R.T + t)
        u1, ok1 = fisheye.project(P1 @ R.T + t)
        up = u1 - u0
        g = np.stack([gx[vq, uq], gy[vq, uq]], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cosv = (up * g).sum(1) / (np.linalg.norm(up, axis=1) * np.linalg.norm(g, axis=1))
        keep = okq & okp & ok0 & ok1 & (sep <= max_step) & (sep > 0) & (cosv >= min_cos)
        if radial_frac > 0:
            rq = np.linalg.norm(Xq - C[:2], axis=1)
            rp = np.linalg.norm(Xp - C[:2], axis=1)
            keep &= rq - rp >= radial_frac * sep
        out.append(0.5 * (Xq[keep] + Xp[keep]))
    return np.concatenate(out) if out else np.zeros((0, 2))


def cluster_points(xy: np.ndarray, res: float = 0.04, link: float = 0.15, min_points: int = 20) -> list[np.ndarray]:
    """Group 2D points by connected components of a dilated occupancy raster."""
    if len(xy) == 0:
        return []
    lo = xy.min(0) - 1.0
    ij = np.floor((xy - lo) / res).astype(int)
    shape = (ij[:, 1].max() + 3, ij[:, 0].max() + 3)
    m = np.zeros(shape, np.uint8)
    m[ij[:, 1], ij[:, 0]] = 1
    k = max(1, int(round(link / res)))
    m = cv2.dilate(m, np.ones((2 * k + 1,) * 2, np.uint8))
    n, comp = cv2.connectedComponents(m, connectivity=8)
    lab = comp[ij[:, 1], ij[:, 0]]
    return [xy[lab == i] for i in range(1, n) if (lab == i).sum() >= min_points]


def rect_from_contacts(xy: np.ndarray, yaw: float | None = None, trim: float = 2.0, band: float = 0.05,
                       min_side_points: int = 5) -> dict:
    """Rectangle from contact (perimeter) points.

    yaw from ``yaw`` or minAreaRect. Each side is first located by a robust percentile of the
    points along the rectangle axis, then re-estimated as the *median* of the points within
    ``band`` of it (extreme percentiles of noisy edge points are biased outward by the noise).
    """
    if yaw is None:
        yaw = rect_from_xy(xy)["yaw"]
    c, s_ = np.cos(yaw), np.sin(yaw)
    a = xy @ np.array([c, s_])
    b = xy @ np.array([-s_, c])
    a0, a1 = np.percentile(a, [trim, 100 - trim])
    b0, b1 = np.percentile(b, [trim, 100 - trim])
    for _ in range(2):
        na0 = a[(np.abs(a - a0) <= band) & (b >= b0) & (b <= b1)]
        na1 = a[(np.abs(a - a1) <= band) & (b >= b0) & (b <= b1)]
        nb0 = b[(np.abs(b - b0) <= band) & (a >= a0) & (a <= a1)]
        nb1 = b[(np.abs(b - b1) <= band) & (a >= a0) & (a <= a1)]
        a0 = float(np.median(na0)) if len(na0) >= min_side_points else a0
        a1 = float(np.median(na1)) if len(na1) >= min_side_points else a1
        b0 = float(np.median(nb0)) if len(nb0) >= min_side_points else b0
        b1 = float(np.median(nb1)) if len(nb1) >= min_side_points else b1
    am, bm = (a0 + a1) / 2, (b0 + b1) / 2
    center = am * np.array([c, s_]) + bm * np.array([-s_, c])
    return {"center": [float(center[0]), float(center[1])], "size": [float(a1 - a0), float(b1 - b0)], "yaw": float(yaw)}


def boxes_from_contacts(points: np.ndarray, min_points: int = 40) -> list[dict]:
    """Contact-edge method: cluster contact points in XY, fit one rectangle per cluster."""
    boxes = []
    for P in cluster_points(points, min_points=min_points):
        if len(P) < min_points:
            continue
        b = rect_from_contacts(P, yaw=rect_from_cells_robust(P, 0.02)["yaw"])
        if b["size"][0] * b["size"][1] >= 0.05:
            boxes.append(b)
    return boxes


def combine_carving_contacts(carved: list[dict], points: np.ndarray, margin: float = 0.10,
                             min_points: int = 40, side_band: float = 0.05, min_side_points: int = 10) -> list[dict]:
    """Combined method: carving finds the boxes (robust grouping), contact edges place their sides.

    For each carved rectangle, the contact points inside it (dilated by ``margin``) are fitted with
    a rectangle (robust yaw + percentile extents). Every side of that rectangle needs >=
    ``min_side_points`` contact points within ``side_band`` of it; an unsupported side (e.g. a face
    against a wall, never seen in contact) is replaced by the carved rectangle's side along the
    same axis. Carved boxes with too few contact points are kept as carved.
    """
    out = []
    for b in carved:
        c, s_ = np.cos(b["yaw"]), np.sin(b["yaw"])
        ax, ay = np.array([c, s_]), np.array([-s_, c])
        ctr = np.asarray(b["center"], float)
        P = points - ctr
        inside = (np.abs(P @ ax) <= b["size"][0] / 2 + margin) & (np.abs(P @ ay) <= b["size"][1] / 2 + margin)
        Q = points[inside]
        if len(Q) < min_points:
            out.append(b)
            continue
        yaw = rect_from_cells_robust(Q, 0.02)["yaw"]
        r = rect_from_contacts(Q, yaw=yaw)
        c2, s2 = np.cos(yaw), np.sin(yaw)
        bx, by = np.array([c2, s2]), np.array([-s2, c2])
        rc = np.asarray(r["center"], float)
        a, bb = (Q - rc) @ bx, (Q - rc) @ by
        ext = {"a0": -r["size"][0] / 2, "a1": r["size"][0] / 2, "b0": -r["size"][1] / 2, "b1": r["size"][1] / 2}
        # carved rectangle extents along the contact axes
        corners = rect_corners(b["center"], b["size"], b["yaw"]) - rc
        ca, cb = corners @ bx, corners @ by
        carved_ext = {"a0": ca.min(), "a1": ca.max(), "b0": cb.min(), "b1": cb.max()}
        for key, coord, other, lo_o, hi_o in (("a0", a, bb, ext["b0"], ext["b1"]), ("a1", a, bb, ext["b0"], ext["b1"]),
                                              ("b0", bb, a, ext["a0"], ext["a1"]), ("b1", bb, a, ext["a0"], ext["a1"])):
            sel = (np.abs(coord - ext[key]) <= side_band) & (other >= lo_o) & (other <= hi_o)
            if sel.sum() < min_side_points:
                ext[key] = float(carved_ext[key])
        a0, a1, b0, b1 = ext["a0"], ext["a1"], ext["b0"], ext["b1"]
        if a1 - a0 <= 0.05 or b1 - b0 <= 0.05:
            out.append(b)
            continue
        cc = rc + (a0 + a1) / 2 * bx + (b0 + b1) / 2 * by
        out.append({"center": [float(cc[0]), float(cc[1])], "size": [float(a1 - a0), float(b1 - b0)], "yaw": float(yaw)})
    return out
