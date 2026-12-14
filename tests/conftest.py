import shutil

import pytest

from fisheyetwin.config import load_config


def have_blender():
    return shutil.which("blender") is not None


@pytest.fixture(scope="session")
def small_cfg():
    return load_config(overrides={"cameras": {"n_cameras": 10, "frames_per_camera": 2}})


@pytest.fixture(scope="session")
def small_scene(tmp_path_factory, small_cfg):
    """A rendered 10-camera x 2-frame scene (requires Blender, ~25 s on GPU)."""
    if not have_blender():
        pytest.skip("Blender not available")
    from fisheyetwin.scene.generate import generate

    out = tmp_path_factory.mktemp("scene") / "scene_0000"
    generate(small_cfg, 0, out, log=lambda *a: None)
    return out
