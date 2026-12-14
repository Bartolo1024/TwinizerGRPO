"""Build the GT scene from a scene spec, save scene.blend, and render all views.

Usage: blender -b --factory-startup -P build_scene.py -- job.json
job.json: {"spec": path, "out_dir": path, "samples", "denoise", "device", "render_beauty": bool,
           "render_aux": bool, "save_blend": bool, "only_images": [ids] | null}

Outputs (in out_dir):
  scene.blend
  images/<id>.png             beauty render
  _aux/<id>.npy               float32 (H, W, 2): [label + 1 (0 = nothing hit), ray distance (m)]
  _blender_render_log.json    camera matrices as set in Blender, device, timings
Pass indices: floor/markers = 1, walls/ceiling = 2, box i = 3 + i  (label = pass_index - 1)
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402  (bundled with Blender)

from bl_common import (add_fisheye_camera, load_json, make_world, new_material,  # noqa: E402
                       reset_scene, script_args, set_output_png, setup_cycles)


# ----------------------------------------------------------------------------- geometry
def mesh_box(name, sx, sy, sz, collection):
    """Axis-aligned box mesh centred at the origin with real dimensions (no object scale)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj


def mesh_plane(name, sx, sy, collection):
    me = bpy.data.meshes.new(name)
    verts = [(-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0), (-sx / 2, sy / 2, 0)]
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for loop, (u, v) in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = (u, v)
    me.update()
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj


# ----------------------------------------------------------------------------- materials
def _node(nt, kind, loc, **inputs):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


def _ramp(nt, loc, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.location = loc
    els = r.color_ramp.elements
    while len(els) > len(stops):
        els.remove(els[-1])
    while len(els) < len(stops):
        els.new(0.5)
    for el, (pos, col) in zip(els, stops):
        el.position = pos
        el.color = (*col, 1.0)
    return r


def _coords(nt, seed):
    tc = _node(nt, "ShaderNodeTexCoord", (-1200, 0))
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1000, 0)
    mp.inputs["Location"].default_value = (seed * 1.37, seed * 0.71, seed * 0.29)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def _speckled(nt, vec, base_out, bsdf_color_in, seed):
    """Multiply a base colour with multi-scale noise + voronoi speckles (gives image texture)."""
    L = nt.links
    n1 = _node(nt, "ShaderNodeTexNoise", (-700, 300), Scale=0.6, Detail=4.0, Roughness=0.5)
    n2 = _node(nt, "ShaderNodeTexNoise", (-700, 100), Scale=7.0, Detail=12.0, Roughness=0.65)
    vo = _node(nt, "ShaderNodeTexVoronoi", (-700, -150), Scale=25.0)
    for n in (n1, n2, vo):
        L.new(vec, n.inputs["Vector"])
    r1 = _ramp(nt, (-450, 300), [(0.3, (0.7, 0.7, 0.7)), (0.7, (1.1, 1.1, 1.1))])
    r2 = _ramp(nt, (-450, 100), [(0.35, (0.75, 0.75, 0.75)), (0.65, (1.15, 1.15, 1.15))])
    r3 = _ramp(nt, (-450, -150), [(0.0, (0.35, 0.35, 0.35)), (0.06, (1.0, 1.0, 1.0))])
    L.new(n1.outputs["Fac"], r1.inputs["Fac"])
    L.new(n2.outputs["Fac"], r2.inputs["Fac"])
    L.new(vo.outputs["Distance"], r3.inputs["Fac"])
    m = base_out
    for i, r in enumerate((r1, r2, r3)):
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = "MULTIPLY"
        mx.location = (-200, 200 - 150 * i)
        mx.inputs["Factor"].default_value = 1.0
        L.new(m, mx.inputs[6])
        L.new(r.outputs["Color"], mx.inputs[7])
        m = mx.outputs[2]
    L.new(m, bsdf_color_in)


def floor_material(tex_id, seed):
    mat, nt, out = new_material(f"Floor_{tex_id}")
    L = nt.links
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (200, 0), Roughness=0.75)
    L.new(bsdf.outputs[0], out.inputs["Surface"])
    vec = _coords(nt, seed)
    if tex_id == 0:  # concrete
        base = _node(nt, "ShaderNodeRGB", (-450, 500))
        base.outputs[0].default_value = (0.42, 0.41, 0.39, 1)
        base_out = base.outputs[0]
    elif tex_id == 1:  # square tiles
        br = _node(nt, "ShaderNodeTexBrick", (-450, 500), Scale=1.0, **{"Mortar Size": 0.012})
        br.offset = 0.0
        br.inputs["Color1"].default_value = (0.55, 0.53, 0.5, 1)
        br.inputs["Color2"].default_value = (0.38, 0.37, 0.36, 1)
        br.inputs["Mortar"].default_value = (0.12, 0.12, 0.12, 1)
        br.inputs["Brick Width"].default_value = 0.6
        br.inputs["Row Height"].default_value = 0.6
        L.new(vec, br.inputs["Vector"])
        base_out = br.outputs["Color"]
    elif tex_id == 2:  # green epoxy
        base = _node(nt, "ShaderNodeRGB", (-450, 500))
        base.outputs[0].default_value = (0.18, 0.32, 0.22, 1)
        base_out = base.outputs[0]
        bsdf.inputs["Roughness"].default_value = 0.45
    elif tex_id == 4:  # checkerboard (OOD)
        ck = _node(nt, "ShaderNodeTexChecker", (-450, 500), Scale=1.0)
        ck.inputs["Color1"].default_value = (0.6, 0.6, 0.58, 1)
        ck.inputs["Color2"].default_value = (0.2, 0.2, 0.22, 1)
        L.new(vec, ck.inputs["Vector"])
        base_out = ck.outputs["Color"]
    elif tex_id == 5:  # dark asphalt (OOD)
        base = _node(nt, "ShaderNodeRGB", (-450, 500))
        base.outputs[0].default_value = (0.08, 0.08, 0.085, 1)
        base_out = base.outputs[0]
        bsdf.inputs["Roughness"].default_value = 0.9
    else:  # wood planks
        wv = _node(nt, "ShaderNodeTexWave", (-450, 500), Scale=0.4, Distortion=6.0, Detail=6.0)
        L.new(vec, wv.inputs["Vector"])
        rp = _ramp(nt, (-300, 500), [(0.2, (0.35, 0.22, 0.12)), (0.8, (0.55, 0.38, 0.22))])
        L.new(wv.outputs["Fac"], rp.inputs["Fac"])
        base_out = rp.outputs["Color"]
    _speckled(nt, vec, base_out, bsdf.inputs["Base Color"], seed)
    return mat


def wall_material():
    mat, nt, out = new_material("Wall")
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (200, 0), Roughness=0.9)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    vec = _coords(nt, 3.0)
    br = _node(nt, "ShaderNodeTexBrick", (-450, 500), Scale=1.0, **{"Mortar Size": 0.01})
    br.inputs["Color1"].default_value = (0.62, 0.6, 0.58, 1)
    br.inputs["Color2"].default_value = (0.55, 0.54, 0.52, 1)
    br.inputs["Mortar"].default_value = (0.4, 0.4, 0.4, 1)
    br.inputs["Brick Width"].default_value = 0.4
    br.inputs["Row Height"].default_value = 0.2
    nt.links.new(vec, br.inputs["Vector"])
    _speckled(nt, vec, br.outputs["Color"], bsdf.inputs["Base Color"], 3.0)
    return mat


def box_material(i, m):
    mat, nt, out = new_material(f"Box_{i:03d}")
    kind, col, seed = m["kind"], m["color"], m["seed"]
    rough, metal = {"cardboard": (0.85, 0.0), "plastic": (0.4, 0.0), "metal": (0.35, 0.8),
                    "wood": (0.7, 0.0)}[kind]
    if kind == "cardboard":
        col = [0.45 + 0.2 * col[0], 0.32 + 0.15 * col[1], 0.18 + 0.1 * col[2]]
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (200, 0), Roughness=rough, Metallic=metal)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    vec = _coords(nt, seed)
    base = _node(nt, "ShaderNodeRGB", (-450, 500))
    base.outputs[0].default_value = (*col, 1)
    _speckled(nt, vec, base.outputs[0], bsdf.inputs["Base Color"], seed)
    return mat


def marker_material(i, image_path):
    mat, nt, out = new_material(f"Marker_{i:03d}")
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (200, 0), Roughness=0.8)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image_path)
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def aux_material():
    """Emission = (pass_index, ray distance, 0): exact labels and depth from one camera ray."""
    mat, nt, out = new_material("AUX_LabelDepth")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    cd = nt.nodes.new("ShaderNodeCameraData")
    cx = nt.nodes.new("ShaderNodeCombineXYZ")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(oi.outputs["Object Index"], cx.inputs["X"])
    nt.links.new(cd.outputs["View Distance"], cx.inputs["Y"])
    nt.links.new(cx.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


# ----------------------------------------------------------------------------- scene
def build(spec, out_dir):
    scene = bpy.context.scene
    col_scene = bpy.data.collections.new("Scene")
    col_cams = bpy.data.collections.new("Cameras")
    col_lights = bpy.data.collections.new("Lights")
    for c in (col_scene, col_cams, col_lights):
        scene.collection.children.link(c)
    W, Lr, Hw = spec["room"]["width"], spec["room"]["length"], spec["room"]["wall_height"]

    floor = mesh_plane("Floor", W, Lr, col_scene)
    floor.location = (W / 2, Lr / 2, 0)
    floor.pass_index = 1
    floor.data.materials.append(floor_material(spec["floor_texture_id"], spec["texture_seed"]))

    wm = wall_material()
    th = 0.2
    walls = [("Wall_S", W + 2 * th, th, (W / 2, -th / 2)), ("Wall_N", W + 2 * th, th, (W / 2, Lr + th / 2)),
             ("Wall_W", th, Lr, (-th / 2, Lr / 2)), ("Wall_E", th, Lr, (W + th / 2, Lr / 2))]
    for name, sx, sy, (x, y) in walls:
        o = mesh_box(name, sx, sy, Hw, col_scene)
        o.location = (x, y, Hw / 2)
        o.pass_index = 2
        o.data.materials.append(wm)
    ceil = mesh_box("Ceiling", W + 2 * th, Lr + 2 * th, th, col_scene)
    ceil.location = (W / 2, Lr / 2, Hw + th / 2)
    ceil.pass_index = 2
    ceil.data.materials.append(wm)

    for b in spec["boxes"]:
        w, l, h = b["size"]
        o = mesh_box(f"Box_{b['id']:03d}", w, l, h, col_scene)
        o.location = (b["center"][0], b["center"][1], h / 2)
        o.rotation_euler = (0, 0, b["yaw"])
        o.pass_index = 1 + b["label"]
        o.data.materials.append(box_material(b["id"], b["material"]))

    for m in spec["markers"]:
        o = mesh_plane(f"Marker_{m['id']:03d}", m["total_size"], m["total_size"], col_scene)
        o.location = (m["center"][0], m["center"][1], 0.001)
        o.rotation_euler = (0, 0, m["yaw"])
        o.pass_index = 1  # markers are part of the floor
        o.data.materials.append(marker_material(m["id"], os.path.join(out_dir, "textures", f"marker_{m['id']:03d}.png")))

    for i, lt in enumerate(spec["lights"]):
        ld = bpy.data.lights.new(f"Light_{i:02d}", "AREA")
        ld.size = lt["size"]
        ld.energy = lt["power"]
        ld.color = tuple(lt.get("color", (1.0, 1.0, 1.0)))
        lo = bpy.data.objects.new(f"Light_{i:02d}", ld)
        lo.location = lt["location"]
        lo.visible_camera = False
        col_lights.objects.link(lo)

    cams = {}
    fov = spec["render"]["fisheye_fov"]
    for im in spec["images"]:
        cams[im["image_id"]] = add_fisheye_camera(im["image_id"], im["blender_matrix_world"], fov, col_cams)
    make_world(scene, (0.8, 0.8, 0.8), 0.05)
    bpy.context.view_layer.update()
    return cams


def main():
    job = load_json(script_args()[0])
    spec = load_json(job["spec"])
    out_dir = os.path.abspath(job["out_dir"])
    scene = reset_scene()
    t0 = time.time()
    cams = build(spec, out_dir)
    device = setup_cycles(scene, job.get("samples", 48), job.get("denoise", True), job.get("device", "auto"))
    scene.cycles.max_bounces = 4
    scene.cycles.seed = int(spec["seed"])
    W, H = spec["render"]["width"], spec["render"]["height"]
    set_output_png(scene, W, H)
    scene.camera = next(iter(cams.values()))
    log = {"device": device, "blender_version": bpy.app.version_string, "build_seconds": time.time() - t0,
           "cameras": {k: [list(r) for r in c.matrix_world] for k, c in cams.items()}}
    if job.get("save_blend", True):
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "scene.blend"), compress=True)
    ids = job.get("only_images") or list(cams.keys())

    if job.get("render_beauty", True):
        t1 = time.time()
        os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
        for k in ids:
            scene.camera = cams[k]
            scene.render.filepath = os.path.join(out_dir, "images", f"{k}.png")
            bpy.ops.render.render(write_still=True)
        log["beauty_seconds"] = time.time() - t1

    if job.get("render_aux", True):
        t1 = time.time()
        aux_dir = os.path.join(out_dir, "_aux")
        os.makedirs(aux_dir, exist_ok=True)
        bpy.context.view_layer.material_override = aux_material()
        scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 0
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        for lo in bpy.data.objects:
            if lo.type == "LIGHT":
                lo.hide_render = True
        s = scene.render.image_settings
        s.file_format = "OPEN_EXR"
        s.color_mode = "RGB"
        s.color_depth = "32"
        s.exr_codec = "ZIP"
        tmp = os.path.join(aux_dir, "_tmp.exr")
        for k in ids:
            scene.camera = cams[k]
            scene.render.filepath = tmp
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(tmp)
            img.colorspace_settings.name = "Non-Color"
            px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(px)
            arr = px.reshape(img.size[1], img.size[0], img.channels)[::-1, :, :2]  # Blender rows are bottom-up
            np.save(os.path.join(aux_dir, f"{k}.npy"), np.ascontiguousarray(arr))
            bpy.data.images.remove(img)
        os.remove(tmp)
        log["aux_seconds"] = time.time() - t1
    log["total_seconds"] = time.time() - t0
    with open(os.path.join(out_dir, "_blender_render_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print("BUILD_DONE", json.dumps({k: v for k, v in log.items() if k != "cameras"}))


if __name__ == "__main__":
    main()
