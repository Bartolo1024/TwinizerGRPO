"""Milestone 1: geometry core round-trips on synthetic points."""

import cv2
import numpy as np
import pytest

from fisheyetwin.geometry.cameras import EquidistantFisheye, Pinhole, pixel_grid
from fisheyetwin.geometry.conventions import (
    blender_matrix_to_cv_extrinsics, camera_center, cv_extrinsics_to_blender_matrix,
    rotation_look_at, rotation_matrix_axis_angle, world_to_cam)
from fisheyetwin.geometry.homography import (
    apply_homography, floor_to_image_homography, image_to_floor_homography, pose_from_floor_homography)
from fisheyetwin.geometry.rectify import rectify_image, rectify_maps

RNG = np.random.default_rng(0)
FE = EquidistantFisheye.from_blender(np.deg2rad(180.0), 640, 640)
PIN = Pinhole.from_fov(np.deg2rad(120.0), 640, 640)


def random_pose(rng, height=(2.5, 6.0), tilt_max_deg=30.0):
    tilt = np.deg2rad(rng.uniform(0, tilt_max_deg))
    az = rng.uniform(0, 2 * np.pi)
    fwd = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
    yaw = rng.uniform(0, 2 * np.pi)
    R = rotation_look_at(fwd, up_hint=(np.cos(yaw), np.sin(yaw), 0.0))
    C = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(*height)])
    return R, -R @ C


def test_fisheye_roundtrip_project_unproject():
    # random directions over the full 180 deg field of view
    n = 20000
    theta = np.sqrt(RNG.uniform(0, 1, n)) * (np.pi / 2)
    phi = RNG.uniform(-np.pi, np.pi, n)
    rays = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1)
    pts = rays * RNG.uniform(0.1, 50, (n, 1))
    uv, valid = FE.project(pts)
    assert valid.all()
    back, valid2 = FE.unproject(uv)
    assert valid2.all()
    err = np.linalg.norm(back - rays, axis=1)
    assert err.max() < 1e-9, err.max()
    # pixel -> ray -> pixel
    px = pixel_grid(640, 640, step=7)
    r, v = FE.unproject(px)
    uv2, _ = FE.project(r[v])
    assert np.abs(uv2 - px[v]).max() < 1e-9


def test_fisheye_matches_cv2_fisheye_with_zero_distortion():
    pts = RNG.normal(size=(500, 3))
    pts[:, 2] = np.abs(pts[:, 2]) + 0.2  # theta < 90 deg for cv2
    ours, _ = FE.project(pts)
    theirs, _ = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), FE.K, np.zeros(4))
    assert np.abs(ours - theirs.reshape(-1, 2)).max() < 1e-6


def test_fisheye_fov_edge():
    # theta = fov/2 lands on the image circle of radius width/2 around the image centre
    uv, valid = FE.project(np.array([[1.0, 0.0, 0.0]]))
    assert valid[0]
    assert abs(uv[0, 0] - (FE.cx + 320.0)) < 1e-9


def test_pinhole_roundtrip():
    px = pixel_grid(640, 640, step=5)
    rays = PIN.unproject(px)
    uv, valid = PIN.project(rays * 3.7)
    assert valid.all()
    assert np.abs(uv - px).max() < 1e-9
    # horizontal FOV is measured between outer pixel edges
    left = PIN.unproject(np.array([[-0.5, PIN.cy]]))[0]
    right = PIN.unproject(np.array([[639.5, PIN.cy]]))[0]
    assert abs(np.arccos(left @ right) - np.deg2rad(120)) < 1e-9


def test_blender_cv_conventions():
    for _ in range(50):
        R, t = random_pose(RNG)
        M = cv_extrinsics_to_blender_matrix(R, t)
        R2, t2 = blender_matrix_to_cv_extrinsics(M)
        assert np.abs(R2 - R).max() < 1e-12 and np.abs(t2 - t).max() < 1e-12
        # Blender camera looks along its local -Z: that must be the OpenCV optical axis (+Z_cv)
        fwd_world_blender = -M[:3, 2]
        assert np.allclose(fwd_world_blender, R[2], atol=1e-12)
        # Blender local +Y (image up) is OpenCV -Y (image down)
        assert np.allclose(M[:3, 1], -R[1], atol=1e-12)


def test_known_blender_pose():
    # A Blender camera with identity rotation at (0,0,4) looks straight down (-Z world),
    # image-up = +Y world. In OpenCV: optical axis -Z world, image-down = -Y world.
    M = np.eye(4)
    M[:3, 3] = [0, 0, 4]
    R, t = blender_matrix_to_cv_extrinsics(M)
    assert np.allclose(camera_center(R, t), [0, 0, 4])
    pc = world_to_cam(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), R, t)
    assert np.allclose(pc[0], [0, 0, 4])        # floor origin straight ahead, 4 m
    assert np.allclose(pc[1], [1, 0, 4])        # +X world -> image right
    assert np.allclose(pc[2], [0, -1, 4])       # +Y world -> image up


def test_floor_homography_consistency():
    for _ in range(50):
        R, t = random_pose(RNG)
        H = image_to_floor_homography(PIN.K, R, t)
        floor = np.column_stack([RNG.uniform(-8, 8, 300), RNG.uniform(-8, 8, 300), np.zeros(300)])
        uv, valid = PIN.project(world_to_cam(floor, R, t))
        if valid.sum() < 4:
            continue
        back = apply_homography(H, uv[valid])
        assert np.abs(back - floor[valid, :2]).max() < 1e-9
        G = floor_to_image_homography(PIN.K, R, t)
        assert np.abs(apply_homography(G, floor[valid, :2]) - uv[valid]).max() < 1e-7


def test_pose_from_homography():
    for _ in range(50):
        R, t = random_pose(RNG)
        H = image_to_floor_homography(PIN.K, R, t) * RNG.choice([-1, 1]) * RNG.uniform(0.1, 10)
        R2, t2 = pose_from_floor_homography(H, PIN.K)
        assert np.abs(R2 - R).max() < 1e-9 and np.abs(t2 - t).max() < 1e-9


def test_rectification_maps_floor_points_consistently():
    """A floor point drawn in the fisheye image must land at its pinhole projection after rectify."""
    R, t = random_pose(np.random.default_rng(3), tilt_max_deg=10)
    floor = np.array([[0.3, -0.8, 0.0], [1.2, 0.4, 0.0], [-0.5, 0.9, 0.0]]) + np.r_[camera_center(R, t)[:2], 0]
    pc = world_to_cam(floor, R, t)
    fe_uv, fe_valid = FE.project(pc)
    pin_uv, pin_valid = PIN.project(pc)
    assert fe_valid.all() and pin_valid.all()
    img = np.zeros((640, 640), np.float32)
    for u, v in fe_uv:  # gaussian blobs at sub-pixel fisheye positions
        yy, xx = np.mgrid[0:640, 0:640]
        img += np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 2.0 ** 2))
    rect = rectify_image(img, FE, PIN, interpolation=cv2.INTER_CUBIC)
    for u, v in pin_uv:
        y0, x0 = int(round(v)), int(round(u))
        win = rect[y0 - 12:y0 + 13, x0 - 12:x0 + 13]
        yy, xx = np.mgrid[y0 - 12:y0 + 13, x0 - 12:x0 + 13]
        c = np.array([(xx * win).sum(), (yy * win).sum()]) / win.sum()
        assert np.linalg.norm(c - [u, v]) < 0.15, (c, u, v)


def test_rectify_maps_valid_region():
    mx, my, valid = rectify_maps(FE, PIN)
    assert valid.all()  # 120 deg pinhole lies fully inside a 180 deg fisheye
    assert abs(mx[320, 320] - FE.cx) < 1.0 and abs(my[320, 320] - FE.cy) < 1.0
