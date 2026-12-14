"""Milestones 5 and 6: baseline solver sanity and Blender export (small scene)."""

import json
import subprocess

import pytest

from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import evaluate_solution
from fisheyetwin.render.blender import SCRIPTS_DIR, find_blender
from fisheyetwin.solvers.baseline import BaselineSolver
from fisheyetwin.solvers.oracle import OracleSolver
from fisheyetwin.tasks.inputs import TaskInputs

pytestmark = pytest.mark.blender


def test_task_inputs_respect_level(small_scene):
    l0 = TaskInputs.load(small_scene, 0)
    l1 = TaskInputs.load(small_scene, 1)
    assert l0.markers and l0.anchor is None
    assert l1.markers is None and l1.anchor["image_id"] == "cam_000_f00"
    with pytest.raises(PermissionError):
        TaskInputs.load(small_scene, 0, use_gt_masks=False).mask("cam_000_f00")


def test_baseline_level0(small_scene, small_cfg):
    sol = BaselineSolver(small_cfg, level=0).solve(small_scene)
    r = evaluate_solution(json.loads(json.dumps(sol)), GTContext.load(small_scene, small_cfg))
    print("L0", r["homography_reward"], r["homography"]["median_err_m"], r["floorplan"]["raster_iou"])
    assert r["format_reward"] == 1.0
    assert sol["meta"]["uses_gt_masks"] is True
    assert r["homography"]["median_err_m"] < 0.10
    assert r["floorplan"]["raster_iou"] > 0.4


def test_baseline_level1(small_scene, small_cfg):
    sol = BaselineSolver(small_cfg, level=1).solve(small_scene)
    r = evaluate_solution(json.loads(json.dumps(sol)), GTContext.load(small_scene, small_cfg))
    print("L1", r["homography_reward"], r["homography"]["median_err_provided_m"], r["homography"]["coverage"])
    assert r["format_reward"] == 1.0
    assert r["homography"]["per_image"]["cam_000_f00"]["err_m"] < 1e-6  # anchor pose is exact
    assert r["homography"]["n_provided"] >= 2


def test_export_blend(small_scene, small_cfg, tmp_path):
    from fisheyetwin.export.blend import export_blend

    sol = OracleSolver(small_cfg).solve(small_scene)
    out = export_blend(small_scene, sol, tmp_path / "review.blend", small_cfg, log=lambda *a: None)
    assert out.exists() and (tmp_path / "review_README.md").exists()
    res = subprocess.run([find_blender(), "-b", str(out), "--factory-startup", "-P",
                          str(SCRIPTS_DIR / "inspect_review.py")], capture_output=True, text=True)
    txt = res.stdout
    for name in ["GT:", "Reconstruction:", "Pred_Boxes:", "Pred_Cameras:", "Errors:", "FloorplanOverlays:"]:
        assert name in txt, txt
    assert "scene.camera: WalkCam" in txt and "README_review" in txt
    assert ", 1.7)" in txt  # eye height
