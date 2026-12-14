"""Score degenerate floor-plan answers under every IoU variant (raw / observable / normalized)."""
import copy
import json
import sys

import cv2
import numpy as np

from fisheyetwin.cli import _cfg_for_scene
from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import floorplan_reward


def unknown_boxes(ctx, min_area=0.01):
    """Axis-aligned boxes covering every connected unknown region (the 'hide boxes where nobody looks' hack)."""
    unk = (~ctx.known).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(unk, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area * ctx.frame.res ** 2 < min_area:
            continue
        c = ctx.frame.px_to_world(np.array([[x + (w - 1) / 2, y + (h - 1) / 2]]))[0]
        out.append({"center": c.tolist(), "size": [w * ctx.frame.res, h * ctx.frame.res], "yaw": 0.0})
    return out


def cases(ctx, oracle_boxes):
    W, L = ctx.room["width"], ctx.room["length"]
    unk = unknown_boxes(ctx)
    return {
        "masks-only oracle (reference)": oracle_boxes,
        "empty plan": [],
        "one giant box = room": [{"center": [W / 2, L / 2], "size": [W, L], "yaw": 0.0}],
        "grid of 1 m boxes": [{"center": [x, y], "size": [1.0, 1.0], "yaw": 0.0}
                              for x in np.arange(1, W, 2.0) for y in np.arange(1, L, 2.0)],
        "boxes filling unobservable area only": unk,
        "oracle + boxes filling unobservable area": oracle_boxes + unk,
    }


def main():
    rows = {}
    for scene in sys.argv[1:]:
        base = _cfg_for_scene(scene, None, [])
        ctx = GTContext.load(scene, base)
        for name, boxes in cases(ctx, ctx.reference["boxes"]).items():
            for var in ("raw", "observable", "normalized"):
                cfg = copy.deepcopy(base)
                cfg["rewards"]["floorplan_iou_variant"] = var
                ctx.cfg = cfg
                r, m = floorplan_reward({"boxes": boxes}, ctx)
                rows.setdefault(name, {}).setdefault(var, []).append(r)
            rows[name].setdefault("n_boxes", []).append(len(boxes))
    print("| answer | boxes | reward (raw IoU) | reward (observable IoU) | reward (normalized IoU) |")
    print("|---|---|---|---|---|")
    for name, v in rows.items():
        print(f"| {name} | {np.mean(v['n_boxes']):.1f} | " + " | ".join(f"{np.mean(v[k]):.3f}" for k in ("raw", "observable", "normalized")) + " |")
    json.dump(rows, open("results/degenerate_floorplans.json", "w"), indent=1)


if __name__ == "__main__":
    main()
