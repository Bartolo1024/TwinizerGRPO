"""Milestone 4: rewards, oracle round-trip, degenerate answers."""

import copy
import json

import numpy as np
import pytest

from fisheyetwin.rewards.context import GTContext
from fisheyetwin.rewards.rewards import compare_rects, evaluate_solution, format_reward
from fisheyetwin.solvers.oracle import OracleSolver
from fisheyetwin.tasks.schema import validate_solution

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def ctx(small_scene, small_cfg):
    return GTContext.load(small_scene, small_cfg)


@pytest.fixture(scope="module")
def oracle_solution(small_scene, small_cfg):
    return OracleSolver(small_cfg).solve(small_scene)


def summary(r):
    return {k: round(r[k], 4) for k in ["format_reward", "homography_reward", "floorplan_reward", "combined_reward"]}


def test_oracle_round_trip(oracle_solution, ctx):
    r = evaluate_solution(oracle_solution, ctx)
    print("oracle", summary(r), r["homography"]["mean_err_m"], r["floorplan"]["raster_iou"])
    assert r["format_reward"] == 1.0
    assert r["homography"]["mean_err_m"] < 0.01
    assert r["homography"]["success@5cm"] == 1.0
    assert r["floorplan"]["raster_iou"] > 0.98
    assert r["floorplan"]["f1@0.5"] == 1.0
    assert r["combined_reward"] > 0.98


def test_oracle_round_trip_through_json(oracle_solution, ctx, tmp_path):
    p = tmp_path / "sol.json"
    p.write_text(json.dumps(oracle_solution))
    assert evaluate_solution(json.loads(p.read_text()), ctx)["combined_reward"] > 0.98


def test_homography_reward_scale_and_sign_invariant(oracle_solution, ctx):
    sol = copy.deepcopy(oracle_solution)
    for i, k in enumerate(sol["homographies"]):
        sol["homographies"][k] = (np.array(sol["homographies"][k]) * (-3.7 if i % 2 else 0.01)).tolist()
    assert evaluate_solution(sol, ctx)["homography"]["mean_err_m"] < 1e-6


def test_degenerate_answers_score_low(oracle_solution, ctx):
    room = ctx.room
    W, L = room["width"], room["length"]
    ids = ctx.image_ids
    cases = {
        "identity_H": {"homographies": {k: np.eye(3).tolist() for k in ids}},
        "zero_H": {"homographies": {k: np.zeros((3, 3)).tolist() for k in ids}},
        "same_H_for_all": {"homographies": {k: oracle_solution["homographies"][ids[0]] for k in ids}},
        "empty_floorplan": {"floorplan": {"boxes": []}},
        "giant_box": {"floorplan": {"boxes": [{"center": [W / 2, L / 2], "size": [W, L], "yaw": 0.0}]}},
        "grid_of_boxes": {"floorplan": {"boxes": [{"center": [x, y], "size": [1.0, 1.0], "yaw": 0.0}
                                                   for x in np.arange(1, W, 2.0) for y in np.arange(1, L, 2.0)]}},
    }
    results = {}
    for name, sol in cases.items():
        r = evaluate_solution(sol, ctx)
        results[name] = summary(r)
        print(name, results[name])
    assert results["identity_H"]["homography_reward"] < 0.01
    assert results["zero_H"]["homography_reward"] < 0.01
    assert results["same_H_for_all"]["homography_reward"] < 0.3
    assert results["empty_floorplan"]["floorplan_reward"] == 0.0
    assert results["giant_box"]["floorplan_reward"] < 0.3
    assert results["grid_of_boxes"]["floorplan_reward"] < 0.3
    for name, r in results.items():
        assert r["combined_reward"] < 0.2, name


def test_partial_outputs(oracle_solution, ctx):
    half = dict(list(oracle_solution["homographies"].items())[: len(ctx.image_ids) // 2])
    r = evaluate_solution({"homographies": half}, ctx)
    assert 0.4 < r["homography_reward"] < 0.6
    assert r["homography"]["coverage"] == pytest.approx(len(half) / r["homography"]["n_images"], abs=0.05)
    assert r["floorplan_reward"] == 0.0
    r = evaluate_solution({"floorplan": oracle_solution["floorplan"]}, ctx)
    assert r["homography_reward"] == 0.0 and r["floorplan_reward"] > 0.98


@pytest.mark.parametrize("bad", [
    None, [], "text", {}, {"homographies": {"cam_000_f00": [[1, 0], [0, 1]]}},
    {"homographies": {"camera0": np.eye(3).tolist()}},
    {"homographies": {"cam_000_f00": [[1, 0, float("nan")], [0, 1, 0], [0, 0, 1]]}},
    {"floorplan": {"boxes": [{"center": [0, 0], "size": [1, -1], "yaw": 0}]}},
    {"floorplan": {"boxes": [{"center": [0, 0], "size": [1, 1]}]}},
    {"floorplan": {"boxes": []}, "extra": 1},
])
def test_format_reward_rejects_malformed(bad, ctx):
    assert format_reward(bad)[0] == 0.0
    assert evaluate_solution(bad, ctx)["combined_reward"] == 0.0


def test_schema_accepts_valid():
    ok, err = validate_solution({"homographies": {"cam_001_f03": np.eye(3).tolist()},
                                 "floorplan": {"boxes": [{"center": [1, 2], "size": [1, 2], "yaw": 0.3, "height": 1}]},
                                 "meta": {"solver": "x"}})
    assert ok, err


def test_compare_rects_symmetries():
    g = {"center": [0, 0], "size": [2.0, 1.0], "yaw": 0.1}
    for p in [{"center": [0, 0], "size": [2.0, 1.0], "yaw": 0.1 + np.pi},
              {"center": [0, 0], "size": [1.0, 2.0], "yaw": 0.1 + np.pi / 2}]:
        c, s, y = compare_rects(g, p)
        assert c < 1e-12 and s < 1e-12 and y < 1e-9
