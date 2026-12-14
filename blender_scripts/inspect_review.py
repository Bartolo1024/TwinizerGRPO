"""Inspect a review .blend: print the collection tree and optionally render a top-down check image.

Usage: blender -b review.blend --factory-startup -P inspect_review.py -- [out.png]
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402

from bl_common import script_args, setup_cycles  # noqa: E402


def tree(col, depth=0):
    kinds = {}
    for o in col.objects:
        kinds[o.type] = kinds.get(o.type, 0) + 1
    print("  " * depth + f"{col.name}: {kinds}")
    for c in col.children:
        tree(c, depth + 1)


def main():
    args = script_args()
    scene = bpy.context.scene
    tree(scene.collection)
    print("scene.camera:", scene.camera.name if scene.camera else None,
          tuple(round(v, 2) for v in scene.camera.location) if scene.camera else None)
    print("texts:", [t.name for t in bpy.data.texts])
    if not args:
        return
    floor = bpy.data.objects["Floor"]
    W, L = floor.dimensions.x, floor.dimensions.y
    for n in ("Ceiling",):
        bpy.data.objects[n].hide_render = True
    cd = bpy.data.cameras.new("TopCheck")
    cd.type = "ORTHO"
    cd.ortho_scale = max(W, L) * 1.05
    co = bpy.data.objects.new("TopCheck", cd)
    co.location = (floor.location.x, floor.location.y, 30)
    scene.collection.objects.link(co)
    scene.camera = co
    setup_cycles(scene, samples=16, denoise=True)
    scene.render.resolution_x = 1100
    scene.render.resolution_y = int(1100 * L / W)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = args[0]
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
