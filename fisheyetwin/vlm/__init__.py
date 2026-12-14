"""Single-image VLM task: "floor points" episodes (Phase 2, milestone 5).

episodes.py  episode construction (rectified image, 4 numbered floor points, GT in the camera-centric frame)
prompts.py   prompt text for the two output modes ("points", "pose")
parser.py    completion -> answer dict (optional <think> block, last JSON object)
reward.py    reward + metrics; H recovery for both modes
"""

DEFAULTS = {
    "frame": "image_up", "min_tilt_forward_deg": 5.0, "episodes_per_image": 3, "frames": [0],
    "marker_radius": 11, "min_pair_dist_px": 110, "min_line_dist_px": 35, "edge_clearance_px": 6,
    "max_point_range": 10.0, "eval_step": 20, "tau": 0.25, "max_point_error": 10.0,
    "success_thresholds": [0.10, 0.25, 0.50],
}


def vlm_cfg(cfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update((cfg or {}).get("vlm", {}) or {})
    return out
