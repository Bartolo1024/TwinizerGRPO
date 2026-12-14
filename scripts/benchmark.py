"""Run oracle + baseline (levels 0 and 1) on several scenes and print a metrics table.

Usage: python scripts/benchmark.py data/scene_0000 data/scene_0001 ... --out results/benchmark.json
Solutions are written to solutions/<scene>_<solver>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fisheyetwin.cli import _cfg_for_scene
from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import evaluate_solution
from fisheyetwin.solvers.baseline import BaselineSolver
from fisheyetwin.solvers.oracle import OracleSolver

COLS = [("combined", lambda r: r["combined_reward"]),
        ("R_hom", lambda r: r["homography_reward"]),
        ("H med cm", lambda r: 100 * r["homography"]["median_err_m"]),
        ("H mean cm", lambda r: 100 * r["homography"]["mean_err_m"]),
        ("@5cm", lambda r: r["homography"]["success@5cm"]),
        ("@10cm", lambda r: r["homography"]["success@10cm"]),
        ("@25cm", lambda r: r["homography"]["success@25cm"]),
        ("cover", lambda r: r["homography"]["coverage"]),
        ("R_fp", lambda r: r["floorplan_reward"]),
        ("IoU", lambda r: r["floorplan"]["raster_iou"]),
        ("F1@.5", lambda r: r["floorplan"]["f1@0.5"]),
        ("ctr cm", lambda r: 100 * r["floorplan"]["center_err_m"]),
        ("yaw deg", lambda r: r["floorplan"]["yaw_err_deg"]),
        ("sec", lambda r: r["_seconds"])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+")
    p.add_argument("--out", default="results/benchmark.json")
    p.add_argument("--solutions", default="solutions")
    a = p.parse_args()
    rows = {}
    for scene in a.scenes:
        name = Path(scene).name
        cfg = _cfg_for_scene(scene, None, [])
        ctx = GTContext.load(scene, cfg)
        solvers = {"oracle": OracleSolver(cfg), "baseline_L0": BaselineSolver(cfg, level=0),
                   "baseline_L1": BaselineSolver(cfg, level=1)}
        for sname, solver in solvers.items():
            t0 = time.time()
            sol = solver.solve(scene)
            dt = time.time() - t0
            sp = Path(a.solutions) / f"{name}_{sname}.json"
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(sol, indent=1, default=float))
            r = evaluate_solution(json.loads(sp.read_text()), ctx)
            r["_seconds"] = dt
            rows[(name, sname)] = r
            print(f"{name} {sname:12s} " + " ".join(f"{c}={f(r):.3f}" for c, f in COLS), flush=True)

    # table (markdown)
    hdr = "| scene | solver | " + " | ".join(c for c, _ in COLS) + " |"
    lines = [hdr, "|" + "---|" * (len(COLS) + 2)]
    for (scene, s), r in rows.items():
        lines.append(f"| {scene} | {s} | " + " | ".join(f"{f(r):.3f}" for _, f in COLS) + " |")
    for s in sorted({s for _, s in rows}):
        rs = [r for (_, ss), r in rows.items() if ss == s]
        lines.append(f"| **mean** | **{s}** | " + " | ".join(f"{np.nanmean([f(r) for r in rs]):.3f}" for _, f in COLS) + " |")
    table = "\n".join(lines)
    print(table)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({f"{k[0]}/{k[1]}": {kk: vv for kk, vv in v.items() if kk != "homography"} | {
        "homography": {kk: vv for kk, vv in v["homography"].items() if kk != "per_image"}} for k, v in rows.items()},
        indent=1, default=float))
    out.with_suffix(".md").write_text(table + "\n")


if __name__ == "__main__":
    main()
