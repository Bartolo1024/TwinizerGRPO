"""Ground-truth reasoning traces for single-image pose episodes (SFT targets).

The visible cue is the nadir point: the image of the floor point directly below the camera, where
vertical edges (box corners, walls) converge. For the ``image_up`` frame,
``R_cam_to_ccf = M0 Rx(tilt) Ry(-roll)`` gives the down direction in camera coordinates
``d = (cos t sin r, sin t, cos t cos r)``, hence the nadir pixel

    u = cx + f tan(roll),    v = cy + f tan(tilt) / cos(roll)

and the inverse  roll = atan((u - cx) / f),  tilt = atan((v - cy) cos(roll) / f).
The trace states the nadir pixel (rounded to whole pixels), then does that arithmetic; the final
answer is computed from the rounded pixel so every number in the trace is consistent.
"""

from __future__ import annotations

import json
import math

import numpy as np


def nadir_pixel(ep: dict) -> tuple[float, float]:
    if ep["frame"] != "image_up":
        raise ValueError("traces are defined for the image_up frame")
    K = np.asarray(ep["K_rect"], float)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    t, r = math.radians(ep["gt"]["tilt_deg"]), math.radians(ep["gt"]["roll_deg"])
    return cx + f * math.tan(r), cy + f * math.tan(t) / math.cos(r)


def pose_from_nadir(u: float, v: float, ep: dict) -> tuple[float, float]:
    K = np.asarray(ep["K_rect"], float)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    r = math.atan((u - cx) / f)
    t = math.atan((v - cy) * math.cos(r) / f)
    return math.degrees(t), math.degrees(r)


def pose_trace(ep: dict, coords: str = "px") -> tuple[str, dict]:
    """(reasoning text without <think> tags, answer dict) for a pose-mode episode.

    coords="rel": the nadir is first stated in Qwen's 0-1000 relative grounding coordinates, then
    converted to pixels (the pixel is the rounded conversion of the stated relative point)."""
    K = np.asarray(ep["K_rect"], float)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    W, H = ep["image_size"]
    nu, nv = nadir_pixel(ep)
    if coords == "rel":
        ru, rv = round(nu / W * 1000), round(nv / H * 1000)
        u, v = round(ru * W / 1000), round(rv * H / 1000)
        where = (f"at about ({ru}, {rv}) in 0-1000 image coordinates, i.e. pixel ({u}, {v}) "
                 f"= ({ru}/1000*{W}, {rv}/1000*{H}).")
    elif coords == "px":
        u, v = round(nu), round(nv)
        where = f"about pixel ({u}, {v})."
    else:
        raise ValueError(coords)
    du, dv = u - cx, v - cy
    tr = du / f
    r = math.atan(tr)
    cr = math.cos(r)
    tt = dv * cr / f
    t = math.atan(tt)
    td, rd = round(math.degrees(t), 1), round(math.degrees(r), 1)
    side_u = "right of" if du > 0 else "left of" if du < 0 else "level with"
    side_v = "below" if dv > 0 else "above" if dv < 0 else "level with"
    lines = [
        "Vertical edges (box corners, walls) all point away from the floor spot directly below the camera; "
        f"extended, they meet at the nadir point, {where}",
        f"Focal length: f = ({W}/2) / tan({ep['hfov_deg']:.0f}/2 deg) = {f:.1f} px; image centre ({cx}, {cy}).",
        f"Horizontal offset du = {u} - {cx} = {du:+.1f} px ({side_u} the centre).",
        f"roll = atan(du / f) = atan({du:+.1f} / {f:.1f}) = atan({tr:+.4f}) = {math.degrees(r):+.1f} deg "
        "(nadir right of centre means the camera looks left: positive roll).",
        f"Vertical offset dv = {v} - {cy} = {dv:+.1f} px ({side_v} the centre).",
        f"tilt = atan(dv * cos(roll) / f) = atan({dv:+.1f} * {cr:.4f} / {f:.1f}) = atan({tt:+.4f}) = "
        f"{math.degrees(t):+.1f} deg (nadir below centre means the camera looks towards the image top: positive tilt).",
    ]
    return "\n".join(lines), {"tilt_deg": td, "roll_deg": rd}


def dihedral(img: np.ndarray, ep: dict, k: int) -> tuple[np.ndarray, dict]:
    """Element k (0-7) of the square's symmetry group applied to a pose episode (training augmentation).

    k bit 0: transpose (u, v) -> (v, u); bit 1: horizontal flip u -> 2cx - u; bit 2: vertical flip v -> 2cy - v.
    Each is a reflection or rotation of the image about the principal point, i.e. the same photo of a mirrored
    or rotated (about the optical axis) scene, so the vertical edges still converge on the moved nadir pixel.
    The returned episode's tilt/roll are recomputed from that pixel (exact: pose_from_nadir inverts
    nadir_pixel); only fields used by pose-mode prompts/targets are kept consistent (not points_px / H).
    """
    if k == 0:
        return img, ep
    K = np.asarray(ep["K_rect"], float)
    cx, cy = K[0, 2], K[1, 2]
    W, H = ep["image_size"]
    if W != H or cx != cy or abs(cx - (W - 1) / 2) > 1e-9:
        raise ValueError("dihedral augmentation needs a square image with a centred principal point")
    u, v = nadir_pixel(ep)
    if k & 1:
        img, (u, v) = img.transpose(1, 0, 2), (v, u)
    if k & 2:
        img, u = img[:, ::-1], 2 * cx - u
    if k & 4:
        img, v = img[::-1], 2 * cy - v
    t, r = pose_from_nadir(u, v, ep)
    ep = {**ep, "gt": {**ep["gt"], "tilt_deg": t, "roll_deg": r}, "augment": k}
    return np.ascontiguousarray(img), ep


def sft_target(ep: dict, mode: str = "pose", variant: str = "trace") -> str:
    """Assistant text that follows a prompt ending in '<think>\\n' (thinking-enabled chat template)."""
    if mode != "pose":
        raise NotImplementedError("only pose-mode traces are implemented")
    text, ans = pose_trace(ep, "rel" if variant == "trace_rel" else "px")
    js = json.dumps(ans)
    if variant in ("trace", "trace_rel"):
        return f"{text}\n</think>\n\n{js}"
    if variant == "answer":
        # no leading newline: "<think>\n" + "\n</think>" would tokenize the two newlines as one "\n\n"
        # token, so training would never see the inference context (prompt ending in a lone "\n")
        return f"</think>\n\n{js}"
    raise ValueError(variant)
