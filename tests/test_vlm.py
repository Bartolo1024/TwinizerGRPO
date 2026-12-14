"""Phase 2, milestone 5: camera-centric frame, point selection, H recovery, parser, rewards."""

import json

import numpy as np
import pytest

from fisheyetwin.geometry.cameras import Pinhole, pixel_grid
from fisheyetwin.geometry.ccf import (FRAMES, ccf_pose, homography_from_pose, rotation_from_tilt_roll,
                                      tilt_roll_from_rotation, world_xy_to_ccf)
from fisheyetwin.geometry.homography import apply_homography, image_to_floor_homography
from fisheyetwin.vlm.episodes import select_points, spread_ok
from fisheyetwin.vlm.parser import parse_completion
from fisheyetwin.vlm.reward import reference_answer, score_answer, score_completion
from tests.test_geometry import random_pose

PIN = Pinhole.from_fov(np.deg2rad(120), 640, 640)
RNG = np.random.default_rng(7)


def synthetic_episode(R, t, frame="image_up", pts=None):
    """Episode dict for an analytic camera (no rendering): all in-range pixels are 'floor'."""
    C = -R.T @ t
    p = ccf_pose(R, C, frame)
    H = image_to_floor_homography(PIN.K, p["R_ccf_to_cam"], p["t"])
    g = pixel_grid(640, 640, step=20, offset=9.5)
    xy, w = apply_homography(H, g, return_w=True)
    ev = g[(w > 0) & (np.linalg.norm(xy, axis=1) < 10)]
    if pts is None:
        pts = np.array([[200.0, 200.0], [450.0, 210.0], [440.0, 460.0], [190.0, 430.0]])
    return {"frame": frame, "camera_height": float(C[2]), "hfov_deg": 120.0, "image_size": [640, 640],
            "K_rect": PIN.K.tolist(), "points_px": pts.tolist(),
            "gt": {"points_ccf": apply_homography(H, pts).tolist(), "tilt_deg": p["tilt_deg"],
                   "roll_deg": p["roll_deg"], "H": H.tolist(), "eval_px": ev.tolist()}}


# ---------------------------------------------------------------- camera-centric frame
@pytest.mark.parametrize("frame", FRAMES)
def test_ccf_tilt_roll_roundtrip(frame):
    for _ in range(200):
        t = RNG.uniform(0 if frame == "forward" else -40, 40)
        r = RNG.uniform(-40, 40) if frame == "image_up" else RNG.uniform(-170, 170)
        if frame == "forward" and t < 1:
            continue
        t2, r2, res = tilt_roll_from_rotation(rotation_from_tilt_roll(t, r, frame), frame)
        assert abs(t2 - t) < 1e-9 and abs(r2 - r) < 1e-9 and res < 1e-12


@pytest.mark.parametrize("frame", FRAMES)
def test_ccf_frame_definition_and_homography(frame):
    for _ in range(100):
        R, t = random_pose(RNG, tilt_max_deg=35)
        C = -R.T @ t
        p = ccf_pose(R, C, frame)
        A, o = p["A_world_to_ccf"], p["origin_world"]
        # origin under the camera, +X along the defining direction, right-handed, Z up
        assert np.allclose(o, [C[0], C[1], 0.0])
        d = -R[1] if frame == "image_up" else R[2]
        assert (A[0] @ d) > 0 and abs(A[1] @ d) < 1e-9 and np.allclose(A[2], [0, 0, 1])
        assert np.isclose(np.linalg.det(A), 1.0)
        assert p["residual"] < 1e-9 and np.isclose(p["height"], C[2])
        # +Y = left: image-left direction (-x_cam) has a positive Y component unless near-degenerate
        if frame == "image_up":
            assert (A[1] @ -R[0]) > 0.5
        # H from (tilt, roll, height) == world H re-expressed in the CCF
        H = homography_from_pose(PIN.K, p["tilt_deg"], p["roll_deg"], p["height"], frame)
        Hw = image_to_floor_homography(PIN.K, R, t)
        px = RNG.uniform(50, 590, (40, 2))
        fw, w = apply_homography(Hw, px, return_w=True)
        ok = (w > 0) & np.all(np.abs(fw - C[:2]) < 20, 1)
        assert np.abs(apply_homography(H, px[ok]) - world_xy_to_ccf(fw[ok], A, o)).max() < 1e-8


def test_image_up_frame_continuous_at_nadir():
    """image_up: two cameras 0.5 deg either side of nadir have almost the same CCF; forward: they don't."""
    from fisheyetwin.geometry.conventions import rotation_look_at

    def X(frame, az):
        th = np.deg2rad(0.5)
        R = rotation_look_at(np.array([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), -np.cos(th)]), (0, 1, 0))
        return ccf_pose(R, np.array([0, 0, 4.0]), frame)["A_world_to_ccf"][0]
    assert X("image_up", 0) @ X("image_up", np.pi) > 0.999
    assert X("forward", 0) @ X("forward", np.pi) < -0.999


# ---------------------------------------------------------------- point selection
def test_point_selection_constraints():
    rng = np.random.default_rng(0)
    cands = np.stack(np.meshgrid(np.arange(0, 640, 8), np.arange(0, 640, 8)), -1).reshape(-1, 2)
    for _ in range(50):
        pts, one_q = select_points(cands, rng, (640, 640), 110, 35)
        assert spread_ok(pts, 110, 35) and one_q
        q = {(int(u >= 320), int(v >= 320)) for u, v in pts}
        assert len(q) == 4
    # candidates only in the left half: quadrant rule dropped, constraints kept
    left = cands[cands[:, 0] < 300]
    pts, one_q = select_points(left, rng, (640, 640), 110, 35)
    assert not one_q and spread_ok(pts, 110, 35)
    # impossible: all candidates on one line
    line = np.stack([np.arange(0, 640, 4), np.full(160, 300)], 1)
    assert select_points(line, rng, (640, 640), 110, 35, tries=50) is None
    assert not spread_ok(np.array([[0, 0], [200, 0], [400, 10], [100, 300.0]]), 110, 35)


# ---------------------------------------------------------------- H recovery, both modes
@pytest.mark.parametrize("frame", FRAMES)
def test_h_recovery_both_modes(frame):
    for _ in range(30):
        R, t = random_pose(RNG, tilt_max_deg=25)
        if frame == "forward" and np.degrees(np.arccos(-R[2, 2])) < 3:
            continue
        ep = synthetic_episode(R, t, frame)
        for mode in ("points", "pose"):
            r = score_answer(reference_answer(ep, mode, "gt"), ep, mode)
            assert r["reward"] > 0.999 and r["mean_err_m"] < 1e-6 and r["success@10cm"], (mode, r)
        # a pose answer and the points it implies score identically
        a = {"tilt_deg": ep["gt"]["tilt_deg"] + 3, "roll_deg": ep["gt"]["roll_deg"] - 2}
        rp = score_answer(a, ep, "pose")
        rq = score_answer(reference_answer(ep, "points", "pose", **a), ep, "points")
        assert abs(rp["mean_err_m"] - rq["mean_err_m"]) < 1e-6
        assert np.allclose(rp["point_err_m"], rq["point_err_m"], atol=1e-6)


# ---------------------------------------------------------------- parser
def test_parser_robustness():
    good = '{"tilt_deg": 12.5, "roll_deg": -3}'
    assert parse_completion(good, "pose")[0] == {"tilt_deg": 12.5, "roll_deg": -3.0}
    assert parse_completion("<think>a {b} {\"x\":1}</think>\nanswer: " + good, "pose")[0]["tilt_deg"] == 12.5
    # last JSON object wins
    two = '{"tilt_deg": 1, "roll_deg": 1} then corrected: {"tilt_deg": 2, "roll_deg": 2}'
    assert parse_completion(two, "pose")[0]["tilt_deg"] == 2
    assert parse_completion("```json\n" + good + "\n```", "pose")[0] is not None
    assert parse_completion("[" + good + "]", "pose")[0] is not None  # an object inside other text still counts
    pts = {"points": [{"id": i, "x": i * 1.0, "y": -i} for i in (3, 1, 4, 2)]}
    a, _ = parse_completion(json.dumps(pts), "points")
    assert a["points"][0] == [1.0, -1.0] and a["points"][3] == [4.0, -4.0]  # ordered by id
    bad = [
        "", "no json here", "{not json}", good[:-1],
        '<think>unclosed ' + good, '<think>a</think><think>b</think>' + good, 'pre <think>x</think>' + good,
        '{"tilt_deg": 12.5}', '{"tilt_deg": 1, "roll_deg": 2, "extra": 3}', '{"tilt_deg": "12", "roll_deg": 0}',
        '{"tilt_deg": NaN, "roll_deg": 0}', '{"tilt_deg": 95, "roll_deg": 0}', '{"tilt_deg": true, "roll_deg": 0}',
        good + ' trailing {"tilt_deg": 1}',  # last object is the invalid one
        json.dumps({"points": pts["points"][:3]}),
        json.dumps({"points": [{"id": 1, "x": 0, "y": 0}] * 4}),
        json.dumps({"points": [{"id": i, "x": 0, "y": 0, "z": 0} for i in (1, 2, 3, 4)]}),
        json.dumps({"points": [{"id": i, "x": 1e6, "y": 0} for i in (1, 2, 3, 4)]}),
    ]
    for b in bad:
        assert parse_completion(b, "pose" if "tilt" in b or "points" not in b else "points")[0] is None, b
    assert parse_completion(good, "points")[0] is None  # wrong mode
    assert parse_completion('{"tilt_deg": -10, "roll_deg": 0}', "pose", frame="forward")[0] is None


# ---------------------------------------------------------------- reward degenerate cases
def test_reward_degenerate_cases():
    rng = np.random.default_rng(11)
    tilted = []
    while len(tilted) < 20:
        R, t = random_pose(rng, tilt_max_deg=25)
        if np.degrees(np.arccos(-R[2, 2])) > 15:
            tilted.append(synthetic_episode(R, t))
    for ep in tilted:
        gt = np.asarray(ep["gt"]["points_ccf"])
        # repeated identical points
        rep = {"points": [gt[0].tolist()] * 4}
        r = score_answer(rep, ep, "points")
        assert r["reward"] == 0 and r["degenerate"] == "repeated points" and not r["success@50cm"]
        # collinear points
        col = {"points": [[0, 0], [1, 1], [2, 2], [5, -3]]}
        assert score_answer(col, ep, "points")["degenerate"] == "collinear points"
        # mirrored answer (Y flipped): a valid-looking homography no camera can produce
        mir = {"points": (gt * [1, -1]).tolist()}
        assert score_answer(mir, ep, "points")["degenerate"] == "mirrored or folded homography"
        # format failure
        r = score_completion("I think the points are near the camera.", ep, "points")
        assert r["reward"] == 0 and not r["format_ok"]
        # nadir answer on a strongly tilted camera: low reward, no success at 25 cm
        for mode in ("points", "pose"):
            r = score_answer(reference_answer(ep, mode, "nadir"), ep, mode)
            assert r["reward"] < 0.3 and not r["success@25cm"], r
    # all-zero points: repeated
    assert score_answer({"points": [[0, 0]] * 4}, tilted[0], "points")["degenerate"] == "repeated points"
    # GT is never degenerate and reward decreases monotonically with a pose error
    ep = tilted[0]
    rs = [score_answer({"tilt_deg": ep["gt"]["tilt_deg"] + d, "roll_deg": ep["gt"]["roll_deg"]}, ep, "pose")["reward"]
          for d in (0, 2, 5, 10)]
    assert all(a > b for a, b in zip(rs, rs[1:]))


@pytest.mark.blender
def test_episodes_from_rendered_scene(small_scene, small_cfg, tmp_path):
    from fisheyetwin.scene.sampler import LABEL_FLOOR
    from fisheyetwin.vlm.episodes import SceneEpisodes
    import cv2

    se = SceneEpisodes(small_scene, small_cfg)
    rng = np.random.default_rng(0)
    eps = []
    for k in se.image_ids():
        eps += se.build(k, rng, image_dir=tmp_path)
    assert len(eps) >= len(se.image_ids())
    for ep in eps:
        P = np.asarray(ep["points_px"])
        assert spread_ok(P, 110, 35)
        _, rmask = se._rectify(ep["image_id"])
        for u, v in np.rint(P).astype(int):  # markers on floor, not on boxes
            assert (rmask[v - 8:v + 9, u - 8:u + 9] == LABEL_FLOOR).all()
        assert np.linalg.norm(np.asarray(ep["gt"]["points_ccf"]), axis=1).max() <= 10.0
        for mode in ("points", "pose"):
            assert score_answer(reference_answer(ep, mode, "gt"), ep, mode)["reward"] > 0.999
        assert cv2.imread(ep["image"]).shape == (640, 640, 3)
