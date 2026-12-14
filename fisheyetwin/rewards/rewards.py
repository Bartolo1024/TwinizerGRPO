"""Reward functions. Each returns (reward in [0, 1], dict of raw metrics).

homography_reward
    For every GT image: rectified grid pixels that see the floor (GT masks) are mapped with the
    predicted and the GT H; the per-image error is the mean floor-plane distance (m), each point
    capped at ``max_point_error``. Per-image reward = exp(-err / tau). The task reward is the mean
    over *all* GT images; missing or degenerate (singular / non-finite) homographies count as
    error = cap (reward ~0), so partial outputs earn proportionally less.
floorplan_reward
    ``w_iou * raster IoU + w_f1 * F1`` where F1 uses Hungarian matching on polygon IoU with a
    match threshold of 0.5. Hungarian box metrics (centre / size / yaw errors) are reported.
format_reward
    1 if the output validates against the schema (finite numbers), else 0.
combined
    weighted sum; 0 if the format is invalid.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry.homography import apply_homography
from ..geometry.shapes import rect_polygon, yaw_difference
from ..gt.floorplan import rasterize_boxes
from ..tasks.schema import validate_solution
from .context import GTContext

THRESHOLDS = (0.05, 0.10, 0.25)


def per_image_homography_error(H_pred, pixels: np.ndarray, floor_gt: np.ndarray, cap: float) -> float:
    if len(pixels) == 0:
        return float("nan")
    H = np.asarray(H_pred, dtype=float)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return cap
    n = np.linalg.norm(H)
    if n == 0 or abs(np.linalg.det(H / n)) < 1e-12:
        return cap
    pred = apply_homography(H, pixels)
    err = np.linalg.norm(pred - floor_gt, axis=1)
    err = np.where(np.isfinite(err), np.minimum(err, cap), cap)
    return float(err.mean())


def homography_reward(homographies: dict | None, ctx: GTContext) -> tuple[float, dict]:
    rc = ctx.cfg["rewards"]
    tau, cap = float(rc["tau"]), float(rc["max_point_error"])
    homographies = homographies or {}
    errs, rewards, per_image = [], [], {}
    provided = 0
    for k in ctx.image_ids:
        if len(ctx.eval_pixels[k]) == 0:
            continue  # image sees no floor: not scored
        if k in homographies:
            provided += 1
            e = per_image_homography_error(homographies[k], ctx.eval_pixels[k], ctx.eval_floor[k], cap)
        else:
            e = cap
        errs.append(e)
        rewards.append(float(np.exp(-e / tau)) if k in homographies else 0.0)
        per_image[k] = {"err_m": e, "reward": rewards[-1], "provided": k in homographies}
    errs = np.array(errs)
    prov = np.array([per_image[k]["err_m"] for k in per_image if per_image[k]["provided"]])
    metrics = {
        "n_images": int(len(errs)),
        "n_provided": int(provided),
        "n_unknown_keys": int(len(set(homographies) - set(ctx.image_ids))),
        "coverage": provided / max(1, len(errs)),
        "mean_err_m": float(errs.mean()) if len(errs) else float("nan"),
        "median_err_m": float(np.median(errs)) if len(errs) else float("nan"),
        "mean_err_provided_m": float(prov.mean()) if len(prov) else float("nan"),
        "median_err_provided_m": float(np.median(prov)) if len(prov) else float("nan"),
        **{f"success@{int(t * 100)}cm": float((errs < t).mean()) if len(errs) else 0.0 for t in THRESHOLDS},
        "per_image": per_image,
    }
    return (float(np.mean(rewards)) if rewards else 0.0), metrics


def compare_rects(g: dict, p: dict) -> tuple[float, float, float]:
    """(centre error m, mean abs size error m, yaw error deg).

    A rectangle's orientation is only defined mod 90 deg (mod 180 deg for its w axis). The yaw
    error is the mod-90 misalignment of the edges; sizes are compared after pairing each
    predicted axis with the closer GT axis, so near-square boxes are not penalised for a w/l swap.
    """
    d = (p["yaw"] - g["yaw"]) % np.pi
    pw, pl = p["size"][0], p["size"][1]
    if np.pi / 4 < d < 3 * np.pi / 4:  # predicted w axis aligns with GT l axis
        pw, pl = pl, pw
    yerr = np.degrees(yaw_difference(p["yaw"], g["yaw"], period=np.pi / 2))
    serr = (abs(g["size"][0] - pw) + abs(g["size"][1] - pl)) / 2
    cerr = float(np.linalg.norm(np.asarray(g["center"], float) - np.asarray(p["center"], float)))
    return cerr, float(serr), float(yerr)


def _iou(pr, gt, region=None):
    if region is not None:
        pr, gt = pr & region, gt & region
    union = np.logical_or(pr, gt).sum()
    return float(np.logical_and(pr, gt).sum() / union) if union else (1.0 if not gt.any() else 0.0)


def raster_ious(boxes: list[dict], ctx: GTContext) -> tuple[float, float]:
    """(raw IoU, observable-only IoU). Observable-only ignores cells whose state no camera can
    determine (free floor never seen): there a prediction is neither right nor wrong."""
    pr = rasterize_boxes(boxes, ctx.frame) > 0
    raw = _iou(pr, ctx.gt_raster)
    obs = _iou(pr, ctx.gt_raster, ctx.known) if ctx.known is not None else raw
    return raw, obs


IOU_VARIANTS = ("raw", "observable", "normalized")


def floorplan_reward(floorplan: dict | None, ctx: GTContext) -> tuple[float, dict]:
    """reward = w_iou * IoU_variant + w_f1 * F1@0.5, IoU_variant from rewards.floorplan_iou_variant:
    raw        raster IoU over the whole room (+1 m margin)
    observable raster IoU over cells whose state is observable (unknown cells excluded)
    normalized min(1, raw IoU / raw IoU of the masks-only oracle with GT poses)
    All three (and normalized_observable) are reported in the metrics."""
    rc = ctx.cfg["rewards"]
    wts = rc["floorplan_weights"]
    variant = rc.get("floorplan_iou_variant", "raw")
    pred = (floorplan or {}).get("boxes", []) if floorplan is not None else []
    gt = ctx.boxes
    iou, iou_obs = raster_ious(pred, ctx)
    ref = ctx.reference or {}
    ref_raw, ref_obs = ref.get("raster_iou"), ref.get("observable_iou")
    iou_norm = iou / ref_raw if ref_raw else float("nan")
    iou_norm_obs = iou_obs / ref_obs if ref_obs else float("nan")

    gpolys = [rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in gt]
    ppolys = [rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in pred]
    M = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gpolys):
        for j, p in enumerate(ppolys):
            if g.intersects(p):
                inter_a = g.intersection(p).area
                M[i, j] = inter_a / (g.area + p.area - inter_a)
    matches = []
    if M.size:
        ri, ci = linear_sum_assignment(-M)
        matches = [(i, j, M[i, j]) for i, j in zip(ri, ci) if M[i, j] >= 0.5]
    tp = len(matches)
    precision = tp / len(pred) if pred else (1.0 if not gt else 0.0)
    recall = tp / len(gt) if gt else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    cerr, serr, yerr, ious = [], [], [], []
    for i, j, m in matches:
        c_e, s_e, y_e = compare_rects(gt[i], pred[j])
        cerr.append(c_e)
        serr.append(s_e)
        yerr.append(y_e)
        ious.append(m)

    def mean(x):
        return float(np.mean(x)) if x else float("nan")

    metrics = {
        "raster_iou": iou, "observable_iou": iou_obs, "normalized_iou": iou_norm,
        "normalized_observable_iou": iou_norm_obs, "reference_masks_oracle_iou": ref_raw,
        "unknown_fraction": float(1 - ctx.known.mean()) if ctx.known is not None else 0.0,
        "iou_variant": variant, "n_gt": len(gt), "n_pred": len(pred), "tp@0.5": tp,
        "precision@0.5": precision, "recall@0.5": recall, "f1@0.5": f1,
        "matched_mean_iou": mean(ious), "center_err_m": mean(cerr), "size_err_m": mean(serr),
        "yaw_err_deg": mean(yerr),
    }
    chosen = {"raw": iou, "observable": iou_obs,
              "normalized": min(1.0, iou_norm) if np.isfinite(iou_norm) else iou}[variant]
    reward = wts["iou"] * chosen + wts["f1"] * f1
    return float(reward), metrics


def format_reward(solution) -> tuple[float, dict]:
    ok, errors = validate_solution(solution)
    return (1.0 if ok else 0.0), {"valid": ok, "errors": errors}


def evaluate_solution(solution, ctx: GTContext) -> dict:
    """All rewards + metrics. Malformed output -> every reward 0."""
    w = ctx.cfg["rewards"]["combined_weights"]
    fr, fm = format_reward(solution)
    if fr == 0.0:
        return {"format_reward": 0.0, "homography_reward": 0.0, "floorplan_reward": 0.0, "combined_reward": 0.0,
                "format": fm, "homography": None, "floorplan": None}
    hr, hm = homography_reward(solution.get("homographies"), ctx)
    pr, pm = floorplan_reward(solution.get("floorplan"), ctx) if "floorplan" in solution else (0.0, None)
    combined = (w["format"] * fr + w["homography"] * hr + w["floorplan"] * pr) / sum(w.values())
    return {"format_reward": fr, "homography_reward": hr, "floorplan_reward": pr, "combined_reward": combined,
            "format": fm, "homography": hm, "floorplan": pm}
