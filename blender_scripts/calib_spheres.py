"""Render small emissive spheres at known 3D points with a fisheye camera (projection check).

Usage: blender -b -P calib_spheres.py -- calib.json out.png
calib.json: {"width", "height", "fov", "camera_matrix_world" (4x4), "spheres": [{"center", "radius"}],
             "samples", "device"}
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402

from bl_common import (add_fisheye_camera, emission_material, load_json, make_world,  # noqa: E402
                       reset_scene, script_args, set_output_png, set_standard_view, setup_cycles)


def main():
    spec_path, out_path = script_args()[:2]
    spec = load_json(spec_path)
    scene = reset_scene()
    used = setup_cycles(scene, samples=spec.get("samples", 64), denoise=False, device=spec.get("device", "auto"))
    make_world(scene, (0, 0, 0), 0.0)
    set_standard_view(scene)
    set_output_png(scene, spec["width"], spec["height"], depth="16", mode="BW")
    scene.cycles.max_bounces = 0
    cam = add_fisheye_camera("CalibCam", spec["camera_matrix_world"], spec["fov"])
    scene.camera = cam
    mat = emission_material("Emit", (1, 1, 1), 1.0)
    for i, s in enumerate(spec["spheres"]):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=s["radius"], location=s["center"])
        o = bpy.context.active_object
        o.name = f"sphere_{i:03d}"
        o.data.materials.append(mat)
        bpy.ops.object.shade_smooth()
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"CALIB_DONE device={used} matrix={[list(r) for r in cam.matrix_world]}")


if __name__ == "__main__":
    main()
