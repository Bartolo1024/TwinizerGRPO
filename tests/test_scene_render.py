"""Milestone 2 (scene sampling + Blender render, sphere projection check) and 3 (ground truth)."""

import json

import cv2
import numpy as np
import pytest

from fisheyetwin.exr import read_exr, write_exr
from fisheyetwin.geometry.shapes import rect_polygon
from fisheyetwin.gt.compute import check_depth_consistency
from fisheyetwin.gt.floorplan import RasterFrame, rasterize_boxes
from fisheyetwin.scene.sampler import LABEL_INVALID, sample_scene

from .conftest import have_blender


def test_scene_sampling_is_deterministic(small_cfg):
    a = sample_scene(small_cfg, 7)
    b = sample_scene(small_cfg, 7)
    c = sample_scene(small_cfg, 8)
    assert json.dumps(a) == json.dumps(b)
    assert json.dumps(a) != json.dumps(c)


def test_scene_constraints(small_cfg):
    for seed in range(10):
        s = sample_scene(small_cfg, seed)
        lo, hi = small_cfg["scene"]["n_boxes"]
        assert 1 <= len(s["boxes"]) <= hi
        polys = [rect_polygon(b["center"], b["size"][:2], b["yaw"]) for b in s["boxes"]]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                assert polys[i].distance(polys[j]) >= small_cfg["scene"]["min_gap"] - 1e-9
        for im in s["images"]:
            C = np.array(im["center"])
            assert 2.4 <= C[2] <= 6.1
            R = np.array(im["R_world_to_cam"])
            assert R[2, 2] < -np.cos(np.deg2rad(small_cfg["cameras"]["tilt_max_deg"] + 4))  # looks down


def test_exr_roundtrip(tmp_path):
    a = np.random.default_rng(0).normal(size=(17, 23)).astype(np.float32)
    write_exr(tmp_path / "a.exr", a)
    b, ch = read_exr(tmp_path / "a.exr")
    assert ch == ["Y"] and np.array_equal(a, b[..., 0])


def test_floorplan_raster_area():
    boxes = [{"center": [3.3, 2.1], "size": [1.7, 0.9], "yaw": 0.4}, {"center": [7.0, 5.0], "size": [2.0, 2.0], "yaw": 0.0}]
    fr = RasterFrame(0, 0, 10, 8, 0.02)
    r = rasterize_boxes(boxes, fr)
    area = (r > 0).sum() * 0.02 ** 2
    assert abs(area - (1.7 * 0.9 + 4.0)) < 0.01


@pytest.mark.blender
@pytest.mark.skipif(not have_blender(), reason="Blender not available")
@pytest.mark.parametrize("fov_deg,seed", [(180.0, 0), (200.0, 1)])
def test_sphere_projection_matches_blender(tmp_path, fov_deg, seed):
    from fisheyetwin.render.calibration import run_calibration

    theta_max = min(85.0, fov_deg / 2 - 3)
    if fov_deg > 180:
        theta_max = fov_deg / 2 - 3  # include rays beyond 90 degrees
    res = run_calibration(tmp_path, fov_deg=fov_deg, seed=seed, theta_max_deg=theta_max)
    print({k: v for k, v in res.items() if k != "per_sphere"})
    assert res["n_matched"] == res["n_spheres"]
    assert res["mean_px"] < 0.5
    assert res["max_px"] < 1.5


@pytest.mark.blender
def test_rendered_scene_outputs(small_scene):
    spec = json.loads((small_scene / "scene_spec.json").read_text())
    ids = [im["image_id"] for im in spec["images"]]
    log = json.loads((small_scene / "logs" / "blender_render_log.json").read_text())
    for im in spec["images"]:
        k = im["image_id"]
        img = cv2.imread(str(small_scene / "images" / f"{k}.png"))
        mask = cv2.imread(str(small_scene / "masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED)
        assert img.shape == (640, 640, 3) and mask.dtype == np.uint16
        labels = set(np.unique(mask).tolist())
        assert 0 in labels and LABEL_INVALID in labels
        assert labels <= {0, 1, LABEL_INVALID} | {b["label"] for b in spec["boxes"]}
        # the matrix Blender actually used equals the spec (float32 round-off only)
        assert np.abs(np.array(log["cameras"][k]) - np.array(im["blender_matrix_world"])).max() < 1e-5
    gt = small_scene / "gt"
    for f in ["cameras.json", "floor_homographies.json", "floorplan.json", "floorplan.png"]:
        assert (gt / f).exists()
    assert (small_scene / "scene.blend").exists()
    assert len(list((small_scene / "debug").glob("*.png"))) == len(ids)
    man = json.loads((small_scene / "manifest.json").read_text())
    assert man["seed"] == 0 and man["textures"]


@pytest.mark.blender
def test_gt_consistent_with_depth_and_masks(small_scene):
    """Floor pixels unprojected with GT depth must lie on Z=0 and agree with the GT homography."""
    r = check_depth_consistency(small_scene)
    print(r)
    assert r["floor_abs_z_mean_m"] < 0.002  # markers sit 1 mm above the floor
    assert r["homography_vs_depth_mean_m"] < 0.002
    assert r["homography_vs_depth_p99_m"] < 0.01
