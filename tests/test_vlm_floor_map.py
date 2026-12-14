"""Multi-image floor-map (stitching) episodes: shared frame, H recovery, parser, reward, seams."""

import json
import math

import numpy as np
import pytest

from fisheyetwin.geometry.homography import apply_homography
from fisheyetwin.vlm.multi import (multi_reference, parse_multi, rigid2, score_multi, score_multi_completion,
                                   SceneMultiEpisodes)

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def map_eps(small_scene, small_cfg):
    sm = SceneMultiEpisodes(small_scene, small_cfg)
    eps = sm.build(np.random.default_rng(0), n_groups=8)
    assert len(eps) >= 4
    return sm, eps


def test_shared_frame_and_overlap(map_eps):
    sm, eps = map_eps
    for ep in eps:
        ims = ep["images"]
        assert 2 <= len(ims) <= 4
        g1 = ims[0]["gt"]
        assert abs(g1["x"]) < 1e-9 and abs(g1["y"]) < 1e-9 and abs(g1["yaw_deg"]) < 1e-6
        ids = [im["image_id"] for im in ims]
        for k in ids:  # every image overlaps another one in the group, none near-duplicates
            ov = [sm.overlap(k, j) for j in ids if j != k]
            assert max(ov) >= sm.mc["min_overlap"] and max(ov) <= sm.mc["max_overlap"]
        # GT seams: the two GT homographies put a correspondence at the same floor point
        for i, pi, j, pj in ep["seams"][:50]:
            a = apply_homography(np.asarray(ims[i - 1]["gt"]["H"]), np.array([pi]))[0]
            b = apply_homography(np.asarray(ims[j - 1]["gt"]["H"]), np.array([pj]))[0]
            assert np.linalg.norm(a - b) < 0.05


def test_pose_parametrisation_reproduces_gt(map_eps):
    _, eps = map_eps
    for ep in eps:
        for mode in ("points", "pose"):
            r = score_multi(multi_reference(ep, mode, "gt"), ep, mode)
            assert r["reward"] > 0.999 and r["seam_err_m"] < 0.05 and r["success@10cm"], r


def test_rigid_motion_of_whole_map_keeps_seams_but_loses_reward(map_eps):
    """Moving every image by the same rigid transform = perfect stitching in the wrong place."""
    _, eps = map_eps
    ep = eps[0]
    G = rigid2(1.0, -0.5, 20.0)
    ans = {"images": [{"points": apply_homography(G @ np.asarray(im["gt"]["H"]), np.asarray(im["points_px"], float)).tolist()}
                      for im in ep["images"]]}
    r = score_multi(ans, ep, "points")
    assert r["seam_err_m"] < 0.05 and r["reward"] < 0.2 and not r["success@50cm"]


def test_degenerate_and_reference_answers(map_eps):
    _, eps = map_eps
    for ep in eps:
        r = score_multi(multi_reference(ep, "pose", "nadir_stack"), ep, "pose")
        assert r["reward"] < 0.3 and r["seam_err_m"] > 0.5
        # same answer copied to every image
        n = len(ep["images"])
        first = multi_reference(ep, "points", "gt")["images"][0]
        rep = score_multi({"images": [first] * n}, ep, "points")
        assert rep["reward"] < 0.75 and not rep["success@50cm"]
        # repeated points in one image: that image scores 0, flagged degenerate
        ans = multi_reference(ep, "points", "gt")
        ans["images"][-1] = {"points": [[0.0, 0.0]] * 4}
        r = score_multi(ans, ep, "points")
        assert r["degenerate"].endswith("repeated points") and r["image_err_m"][-1] == 10.0
        assert abs(r["reward"] - (n - 1) / n) < 1e-6


def test_multi_parser(map_eps):
    _, eps = map_eps
    ep = eps[0]
    n = len(ep["images"])
    good = json.dumps({"images": [{"image": i + 1, **p} for i, p in enumerate(multi_reference(ep, "pose", "gt")["images"])]})
    assert parse_multi("<think>x</think>" + good, "pose", n)[0] is not None
    assert score_multi_completion(good, ep, "pose")["reward"] > 0.999
    obj = json.loads(good)
    bad = []
    bad.append(json.dumps({"images": obj["images"][:-1]}))                       # missing image
    o = json.loads(good); o["images"][0]["x"] = 0; bad.append(json.dumps(o))     # image 1 has no x
    o = json.loads(good); del o["images"][1]["yaw_deg"]; bad.append(json.dumps(o))
    o = json.loads(good); o["images"][1]["image"] = 1; bad.append(json.dumps(o))  # duplicate number
    o = json.loads(good); o["images"][1]["x"] = math.inf; bad.append(json.dumps(o))
    bad.append(json.dumps({"images": obj["images"], "extra": 1}))
    for b in bad:
        assert parse_multi(b, "pose", n)[0] is None, b
        assert score_multi_completion(b, ep, "pose")["reward"] == 0.0
    # order of entries does not matter, the image number does
    o = json.loads(good); o["images"] = o["images"][::-1]
    assert score_multi_completion(json.dumps(o), ep, "pose")["reward"] > 0.999
