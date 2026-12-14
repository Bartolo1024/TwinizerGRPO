"""FisheyeTwin command line interface.

  fisheyetwin generate     --config configs/default.yaml --seed 0 --out data/scene_0000
  fisheyetwin solve        --solver {oracle,baseline} --scene data/scene_0000 --out solutions/x.json
  fisheyetwin evaluate     --scene data/scene_0000 --solution solutions/x.json
  fisheyetwin export-blend --scene data/scene_0000 --solution solutions/x.json --out review.blend
  fisheyetwin calibrate-check --out calib/   (sphere projection check against Blender)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from .config import load_config, set_dotted


def _cfg_for_scene(scene: str | Path, config: str | None, sets: list[str]) -> dict:
    """Config used to generate the scene (from its manifest), optionally overridden."""
    man = Path(scene) / "manifest.json"
    if config is None and man.exists():
        from .config import deep_update
        cfg = deep_update(load_config(), json.loads(man.read_text())["config"])
    else:
        cfg = load_config(config)
    _apply_sets(cfg, sets)
    return cfg


def _apply_sets(cfg, sets):
    for s in sets or []:
        k, v = s.split("=", 1)
        set_dotted(cfg, k, yaml.safe_load(v))


def cmd_generate(a):
    cfg = load_config(a.config)
    if a.n_cameras is not None:
        cfg["cameras"]["n_cameras"] = a.n_cameras
    if a.frames_per_camera is not None:
        cfg["cameras"]["frames_per_camera"] = a.frames_per_camera
    if a.samples is not None:
        cfg["render"]["samples"] = a.samples
    if a.resolution is not None:
        cfg["render"]["width"] = cfg["render"]["height"] = a.resolution
    if a.no_depth:
        cfg["render"]["depth"] = False
    _apply_sets(cfg, a.set)
    from .scene.generate import generate
    generate(cfg, a.seed, a.out, write_debug=not a.no_debug)


def cmd_solve(a):
    cfg = _cfg_for_scene(a.scene, a.config, a.set)
    from .solvers.base import get_solver
    kw = {}
    if a.solver == "baseline":
        kw = {"level": a.level, "verbose": True}
    elif a.oracle_method:
        kw = {"method": a.oracle_method}
    t0 = time.time()
    sol = get_solver(a.solver, cfg, **kw).solve(a.scene)
    sol.setdefault("meta", {})["solve_seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(sol, indent=1, default=float))
    print(f"[solve] {a.solver} -> {a.out} ({time.time() - t0:.1f}s, {len(sol.get('homographies', {}))} homographies, "
          f"{len(sol.get('floorplan', {}).get('boxes', []))} boxes)")


def format_report(r: dict) -> str:
    lines = ["rewards:"]
    for k in ["format_reward", "homography_reward", "floorplan_reward", "combined_reward"]:
        lines.append(f"  {k:<22s} {r[k]:.4f}")
    if not r["format"]["valid"]:
        lines.append("format errors:")
        lines += [f"  - {e}" for e in r["format"]["errors"]]
        return "\n".join(lines)
    h = r["homography"]
    lines.append("homography (Task A):")
    for k in ["n_images", "n_provided", "coverage", "mean_err_m", "median_err_m", "mean_err_provided_m",
              "median_err_provided_m", "success@5cm", "success@10cm", "success@25cm"]:
        v = h[k]
        lines.append(f"  {k:<22s} {v:.4f}" if isinstance(v, float) else f"  {k:<22s} {v}")
    if r["floorplan"] is not None:
        lines.append("floor plan (Task B):")
        for k, v in r["floorplan"].items():
            lines.append(f"  {k:<22s} {v:.4f}" if isinstance(v, float) else f"  {k:<22s} {v}")
    return "\n".join(lines)


def cmd_evaluate(a):
    cfg = _cfg_for_scene(a.scene, a.config, a.set)
    from .rewards.context import GTContext
    from .rewards.rewards import evaluate_solution
    try:
        sol = json.loads(Path(a.solution).read_text())
    except json.JSONDecodeError as e:
        sol = None
        print(f"solution is not valid JSON: {e}")
    r = evaluate_solution(sol, GTContext.load(a.scene, cfg))
    print(format_report(r))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, default=float))


def cmd_export(a):
    cfg = _cfg_for_scene(a.scene, a.config, a.set)
    from .export.blend import export_blend
    from .rewards.context import GTContext
    from .rewards.rewards import evaluate_solution
    sol = json.loads(Path(a.solution).read_text()) if a.solution else {"floorplan": {"boxes": []}}
    r = evaluate_solution(sol, GTContext.load(a.scene, cfg))
    metrics = {k: round(r[k], 4) for k in ["homography_reward", "floorplan_reward", "combined_reward"]}
    if r["homography"]:
        metrics["homography_median_err_m"] = round(r["homography"]["median_err_m"], 4)
    if r["floorplan"]:
        metrics["floorplan_raster_iou"] = round(r["floorplan"]["raster_iou"], 4)
    export_blend(a.scene, sol, a.out, cfg, metrics=metrics, default_height=a.default_height)


def cmd_calib(a):
    from .render.calibration import run_calibration
    res = run_calibration(a.out, fov_deg=a.fov, seed=a.seed, width=a.resolution)
    res.pop("per_sphere")
    print(json.dumps(res, indent=1))
    ok = res["mean_px"] < 0.5 and res["max_px"] < 1.5 and res["n_matched"] == res["n_spheres"]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="fisheyetwin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="sample + render a scene with full ground truth")
    g.add_argument("--config", default=None)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True)
    g.add_argument("--n-cameras", type=int)
    g.add_argument("--frames-per-camera", type=int)
    g.add_argument("--samples", type=int)
    g.add_argument("--resolution", type=int, help="square fisheye resolution (px)")
    g.add_argument("--no-depth", action="store_true")
    g.add_argument("--no-debug", action="store_true", help="skip debug/ overlay images")
    g.add_argument("--set", action="append", help="dotted config override, e.g. scene.n_boxes=[5,10]")
    g.set_defaults(fn=cmd_generate)

    s = sub.add_parser("solve", help="run a solver on a scene")
    s.add_argument("--solver", choices=["oracle", "baseline"], required=True)
    s.add_argument("--scene", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--level", type=int, default=None, help="baseline difficulty level (0 or 1)")
    s.add_argument("--oracle-method", choices=["depth", "carving", "contact", "combined"], default=None)
    s.add_argument("--config", default=None)
    s.add_argument("--set", action="append")
    s.set_defaults(fn=cmd_solve)

    e = sub.add_parser("evaluate", help="score a solution")
    e.add_argument("--scene", required=True)
    e.add_argument("--solution", required=True)
    e.add_argument("--config", default=None)
    e.add_argument("--json", default=None, help="also write the full result (incl. per-image) here")
    e.add_argument("--set", action="append")
    e.set_defaults(fn=cmd_evaluate)

    x = sub.add_parser("export-blend", help="write a review .blend (GT + reconstruction + errors)")
    x.add_argument("--scene", required=True)
    x.add_argument("--solution", default=None)
    x.add_argument("--out", required=True)
    x.add_argument("--default-height", type=float, default=1.0)
    x.add_argument("--config", default=None)
    x.add_argument("--set", action="append")
    x.set_defaults(fn=cmd_export)

    c = sub.add_parser("calibrate-check", help="verify the fisheye model against Blender with emissive spheres")
    c.add_argument("--out", required=True)
    c.add_argument("--fov", type=float, default=180.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--resolution", type=int, default=640)
    c.set_defaults(fn=cmd_calib)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
