"""`fisheyetwin generate`: sample -> render (Blender) -> masks/depth -> ground truth -> manifest."""

from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from .. import __version__
from ..exr import write_exr
from ..gt.compute import compute_gt, fisheye_from_spec, postprocess_aux
from ..render.blender import blender_version, run_blender
from .sampler import sample_scene

TEXTURE_PROVENANCE = [
    {"asset": "floor/wall/box materials", "source": "procedural Blender shader nodes (noise, voronoi, brick, wave) "
     "built by blender_scripts/build_scene.py", "license": "no external asset; generated, project licence"},
    {"asset": "ArUco marker textures", "source": "generated with OpenCV cv2.aruco.generateImageMarker",
     "license": "generated, no external asset (OpenCV is Apache-2.0)"},
]


def write_marker_textures(spec: dict, out_dir: Path, px: int = 384) -> None:
    if not spec["markers"]:
        return
    tex = out_dir / "textures"
    tex.mkdir(parents=True, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["marker_dictionary"]))
    for m in spec["markers"]:
        img = cv2.aruco.generateImageMarker(d, m["id"], px)
        border = px // 6  # one marker cell of white quiet zone
        img = cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(str(tex / f"marker_{m['id']:03d}.png"), img)


def generate(cfg: dict, seed: int, out_dir: str | Path, write_debug: bool = True, log=print,
             spec: dict | None = None, render_beauty: bool | None = None, save_blend: bool = True,
             reward_refs: bool = True) -> dict:
    """Sample (or take ``spec`` as given, e.g. a modified copy of another scene's spec), render, build GT.

    ``render_beauty=False`` renders only labels + depth (enough for geometry experiments);
    default: ``cfg["render"].get("beauty", True)``.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if spec is None:
        spec = sample_scene(cfg, seed)
    if render_beauty is None:
        render_beauty = cfg["render"].get("beauty", True)
    (out_dir / "scene_spec.json").write_text(json.dumps(spec, indent=1))
    write_marker_textures(spec, out_dir)
    log(f"[generate] seed={seed} room={spec['room']['width']:.1f}x{spec['room']['length']:.1f} m, "
        f"{len(spec['boxes'])} boxes, {len(spec['markers'])} markers, {len(spec['images'])} images")

    rc = cfg["render"]
    job = {"spec": str(out_dir / "scene_spec.json"), "out_dir": str(out_dir), "samples": rc["samples"],
           "denoise": rc["denoise"], "device": rc["device"], "render_beauty": bool(render_beauty), "render_aux": True,
           "save_blend": bool(save_blend)}
    (out_dir / "_render_job.json").write_text(json.dumps(job, indent=1))
    _, render_s = run_blender("build_scene.py", [out_dir / "_render_job.json"], exe=rc.get("blender", "blender"),
                              log_path=out_dir / "logs" / "blender_render.log")
    blog = json.loads((out_dir / "_blender_render_log.json").read_text())
    log(f"[generate] Blender done in {render_s:.1f}s on {blog['device']} "
        f"(beauty {blog.get('beauty_seconds', 0):.1f}s, aux {blog.get('aux_seconds', 0):.1f}s)")

    # aux -> masks + depth
    fe = fisheye_from_spec(spec)
    (out_dir / "masks").mkdir(exist_ok=True)
    if rc.get("depth", True):
        (out_dir / "depth").mkdir(exist_ok=True)
    for im in spec["images"]:
        k = im["image_id"]
        aux = np.load(out_dir / "_aux" / f"{k}.npy")
        mask, depth = postprocess_aux(aux, fe)
        cv2.imwrite(str(out_dir / "masks" / f"{k}.png"), mask)
        if rc.get("depth", True):
            write_exr(out_dir / "depth" / f"{k}.exr", depth)
    shutil.rmtree(out_dir / "_aux")
    (out_dir / "_render_job.json").unlink()
    (out_dir / "logs").mkdir(exist_ok=True)
    shutil.move(out_dir / "_blender_render_log.json", out_dir / "logs" / "blender_render_log.json")

    t1 = time.time()
    gt_info = compute_gt(out_dir, spec, cfg, write_debug=write_debug and render_beauty)
    if reward_refs:  # cached floor-plan reward references: observable-floor map + masks-only oracle IoU
        from ..gt.observability import compute_observability
        from ..rewards.context import GTContext
        compute_observability(out_dir, res=cfg["rewards"]["floorplan_resolution"])
        GTContext.load(out_dir, cfg)
    gt_s = time.time() - t1

    manifest = {
        "fisheyetwin_version": __version__,
        "seed": int(seed),
        "config": cfg,
        "versions": {"blender": blender_version(rc.get("blender", "blender")), "python": platform.python_version(),
                     "numpy": np.__version__, "opencv": cv2.__version__},
        "render": {"engine": "CYCLES", "device": blog["device"], "beauty": bool(render_beauty), "width": rc["width"], "height": rc["height"],
                   "samples": rc["samples"], "denoise": rc["denoise"],
                   "camera": "PANO / FISHEYE_EQUIDISTANT", "fisheye_fov_rad": spec["render"]["fisheye_fov"],
                   "labels_and_depth": "separate 1-spp pass, box filter 0.01 px, emission = (pass_index, ray distance)"},
        "timing_seconds": {"blender_total": render_s, "beauty": blog.get("beauty_seconds"),
                           "aux": blog.get("aux_seconds"), "gt": gt_s, "total": time.time() - t0},
        "textures": TEXTURE_PROVENANCE,
        "counts": gt_info,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"[generate] done in {time.time() - t0:.1f}s -> {out_dir}")
    return manifest
