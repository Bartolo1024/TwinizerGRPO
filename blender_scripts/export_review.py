"""Build a review .blend: GT scene (opened file) + Reconstruction + Errors + floor-plan overlays.

Usage: blender -b scene.blend --factory-startup -P export_review.py -- export_job.json
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from bl_common import load_json, new_material, script_args  # noqa: E402

from build_scene import mesh_box, mesh_plane  # noqa: E402  (pure helpers; module has no side effects on import)


def _transparent_mix(nt, out, shader_socket, alpha_value=None, alpha_socket=None):
    """Surface = mix(Transparent, shader, alpha). (Principled 'Alpha' renders black in Cycles 5.2 here.)"""
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    if alpha_socket is not None:
        nt.links.new(alpha_socket, mx.inputs[0])
    else:
        mx.inputs[0].default_value = alpha_value
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(shader_socket, mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])


def _blended(mat):
    for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        try:
            setattr(mat, attr, val)
        except (AttributeError, TypeError):
            pass


def flat_material(name, color, alpha=1.0, emission=0.0):
    mat, nt, out = new_material(name)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = (*color, alpha)  # solid-mode viewport colour
    if alpha < 1:
        _transparent_mix(nt, out, bsdf.outputs[0], alpha_value=alpha)
        _blended(mat)
    else:
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def image_material(name, path):
    mat, nt, out = new_material(name)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path)
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 1.0
    _transparent_mix(nt, out, bsdf.outputs[0], alpha_socket=tex.outputs["Alpha"])
    _blended(mat)
    return mat


def tube(name, p0, p1, radius, mat, col):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (*p0, 1)
    sp.points[1].co = (*p1, 1)
    o = bpy.data.objects.new(name, cu)
    o.data.materials.append(mat)
    col.objects.link(o)
    return o


def main():
    job = load_json(script_args()[0])
    scene = bpy.context.scene
    root = scene.collection

    # --- GT: move existing top-level collections/objects under "GT"
    gt = bpy.data.collections.new("GT")
    for c in list(root.children):
        root.children.unlink(c)
        gt.children.link(c)
    for o in list(root.objects):
        root.objects.unlink(o)
        gt.objects.link(o)
    root.children.link(gt)
    ceil = bpy.data.objects.get("Ceiling")
    if ceil is not None:
        ceil.hide_viewport = True  # look into the room from above; toggle in the outliner
    for o in bpy.data.objects:
        if o.type == "CAMERA":
            o.data.display_size = 0.3

    # --- Reconstruction
    rec = bpy.data.collections.new("Reconstruction")
    root.children.link(rec)
    rec_boxes = bpy.data.collections.new("Pred_Boxes")
    rec_cams = bpy.data.collections.new("Pred_Cameras")
    rec.children.link(rec_boxes)
    rec.children.link(rec_cams)
    pm = flat_material("Pred_Box", (1.0, 0.45, 0.05), alpha=0.45)
    for i, b in enumerate(job["pred_boxes"]):
        h = b["height"]
        o = mesh_box(f"Pred_Box_{i:03d}", b["size"][0], b["size"][1], h, rec_boxes)
        o.location = (b["center"][0], b["center"][1], h / 2)
        o.rotation_euler = (0, 0, b["yaw"])
        o.data.materials.append(pm)
        o.show_wire = True
    for c in job["pred_cameras"]:
        cd = bpy.data.cameras.new(c["name"])
        cd.type = "PERSP"
        cd.sensor_fit = "HORIZONTAL"
        cd.angle = job["rect_hfov"]
        cd.display_size = 0.4
        o = bpy.data.objects.new(c["name"], cd)
        o.matrix_world = Matrix(c["matrix_world"])
        rec_cams.objects.link(o)

    # --- Errors
    errc = bpy.data.collections.new("Errors")
    root.children.link(errc)
    for i, e in enumerate(job["errors"]):
        m = flat_material(f"Err_{i:03d}", tuple(e["color"]), emission=2.0)
        z = 0.05
        tube(f"Err_{i:03d}_{e['err']:.3f}m", (*e["from"], z), (*e["to"], z), 0.02, m, errc)
        tube(f"Err_{i:03d}_pin", (*e["from"], 0.0), (*e["from"], 0.6), 0.015, m, errc)
    mm = flat_material("Missed_GT", (1, 0, 0), emission=3.0)
    for i, c in enumerate(job["missed"]):
        tube(f"Missed_GT_{i:03d}", (*c, 0.0), (*c, 2.5), 0.04, mm, errc)
    sm = flat_material("Spurious_Pred", (1, 0, 1), emission=3.0)
    for i, c in enumerate(job["spurious"]):
        tube(f"Spurious_Pred_{i:03d}", (*c, 0.0), (*c, 2.5), 0.04, sm, errc)

    # --- floor-plan overlays
    fpc = bpy.data.collections.new("FloorplanOverlays")
    root.children.link(fpc)
    pl = job["floorplan_plane"]
    for f in job["floorplans"]:
        o = mesh_plane(f["name"], pl["size"][0], pl["size"][1], fpc)
        o.location = (pl["center"][0], pl["center"][1], f["z"])
        o.data.materials.append(image_material(f["name"], f["image"]))
        if f.get("hidden"):
            o.hide_viewport = True
            o.hide_render = True

    # --- walk camera at eye height
    wc = bpy.data.cameras.new("WalkCam")
    wc.lens = 18.0
    wo = bpy.data.objects.new("WalkCam", wc)
    loc = Vector(job["walk_camera"]["location"])
    target = Vector(job["walk_camera"]["look_at"])
    wo.location = loc
    direction = target - loc
    if direction.length < 1e-6:
        direction = Vector((1, 0, 0))
    wo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    root.objects.link(wo)
    scene.camera = wo

    # --- README inside the file
    txt = bpy.data.texts.new("README_review")
    txt.write(job["readme"])

    # viewport defaults where a UI exists
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.shading.type = "MATERIAL"
                        sp.clip_end = 500
            if area.type == "TEXT_EDITOR":
                area.spaces[0].text = txt
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=job["out"], compress=True)
    print("EXPORT_DONE", job["out"])


if __name__ == "__main__":
    main()
