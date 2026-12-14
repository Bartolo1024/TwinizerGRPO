import json
import math

import numpy as np
import pytest

from fisheyetwin.geometry.ccf import rotation_from_tilt_roll
from fisheyetwin.vlm.parser import parse_completion
from fisheyetwin.vlm.traces import nadir_pixel, pose_from_nadir, pose_trace, sft_target

F = 320 / math.tan(math.radians(60))
K = [[F, 0, 319.5], [0, F, 319.5], [0, 0, 1]]


def _ep(t, r):
    return {"frame": "image_up", "K_rect": K, "image_size": [640, 640], "hfov_deg": 120.0,
            "gt": {"tilt_deg": t, "roll_deg": r}}


@pytest.mark.parametrize("t,r", [(0, 0), (12.3, -7.1), (-20, 15), (5, 24)])
def test_nadir_matches_rotation(t, r):
    R = rotation_from_tilt_roll(t, r, "image_up")  # ccf -> cam
    d = R @ np.array([0, 0, -1.0])
    p = np.array(K) @ d
    u, v = nadir_pixel(_ep(t, r))
    assert np.allclose([u, v], p[:2] / p[2], atol=1e-9)
    assert np.allclose(pose_from_nadir(u, v, _ep(t, r)), (t, r), atol=1e-9)


def test_sign_conventions():
    u, v = nadir_pixel(_ep(10, 0))
    assert v > 319.5 and abs(u - 319.5) < 1e-9  # looks towards image top -> nadir below centre
    u, v = nadir_pixel(_ep(0, 10))
    assert u > 319.5  # positive roll -> nadir right of centre


def test_trace_parses_and_is_close():
    ep = _ep(-11.7, 3.7)
    text, ans = pose_trace(ep)
    assert abs(ans["tilt_deg"] + 11.7) < 0.3 and abs(ans["roll_deg"] - 3.7) < 0.3
    parsed, info = parse_completion("<think>\n" + sft_target(ep), "pose", "image_up")
    assert info["error"] is None and info["has_think"]
    assert parsed["tilt_deg"] == ans["tilt_deg"] and parsed["roll_deg"] == ans["roll_deg"]
    answer_only = sft_target(ep, variant="answer")
    assert json.loads(answer_only.split("</think>")[1]) == ans


def test_dihedral_moves_nadir_with_image():
    import cv2
    from fisheyetwin.vlm.traces import dihedral, nadir_pixel

    ep = _ep(13.0, -8.0)
    W, H = ep["image_size"]
    img = np.zeros((H, W, 3), np.uint8)
    u, v = nadir_pixel(ep)
    cv2.circle(img, (int(round(u)), int(round(v))), 3, (255, 255, 255), -1)
    seen = set()
    for k in range(8):
        im2, ep2 = dihedral(img, ep, k)
        u2, v2 = nadir_pixel(ep2)
        ys, xs = np.nonzero(im2[..., 0])
        assert abs(xs.mean() - u2) < 1.0 and abs(ys.mean() - v2) < 1.0, k
        seen.add((round(ep2["gt"]["tilt_deg"], 6), round(ep2["gt"]["roll_deg"], 6)))
    assert len(seen) == 8


def test_trace_rel_variant_consistent():
    import json as _json
    import re

    from fisheyetwin.vlm.traces import pose_from_nadir, sft_target

    ep = _ep(-17.4, 9.2)
    t = sft_target(ep, "pose", "trace_rel")
    ru, rv, u, v = map(int, re.search(r"\((\d+), (\d+)\) in 0-1000 image coordinates, i.e. pixel \((\d+), (\d+)\)", t).groups())
    assert (u, v) == (round(ru * 640 / 1000), round(rv * 640 / 1000))
    ans = _json.loads(t.rsplit("\n", 1)[1])
    td, rd = pose_from_nadir(u, v, ep)
    assert (ans["tilt_deg"], ans["roll_deg"]) == (round(td, 1), round(rd, 1))
    assert abs(ans["tilt_deg"] + 17.4) < 0.5 and abs(ans["roll_deg"] - 9.2) < 0.5
