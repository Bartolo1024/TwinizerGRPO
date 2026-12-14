"""Subprocess wrapper around headless Blender. No bpy import in the main environment."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "blender_scripts"


class BlenderError(RuntimeError):
    pass


def find_blender(exe: str = "blender") -> str:
    exe = os.environ.get("FISHEYETWIN_BLENDER", exe)
    path = shutil.which(exe)
    if path is None:
        raise BlenderError(f"Blender executable '{exe}' not found (set FISHEYETWIN_BLENDER)")
    return path


def blender_version(exe: str = "blender") -> str:
    out = subprocess.run([find_blender(exe), "--version"], capture_output=True, text=True).stdout
    m = re.search(r"Blender\s+([\d.]+.*)", out)
    return m.group(1).strip() if m else out.strip().splitlines()[0]


def run_blender(script: str, args: list[str], exe: str = "blender", log_path: str | Path | None = None,
                blend_file: str | Path | None = None, timeout: float | None = None) -> tuple[str, float]:
    """Run ``blender -b [file] --factory-startup -P script -- args``. Returns (stdout, seconds)."""
    cmd = [find_blender(exe), "-b"]
    if blend_file is not None:
        cmd.append(str(blend_file))
    cmd += ["--factory-startup", "-noaudio", "-P", str(SCRIPTS_DIR / script), "--", *map(str, args)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    out = proc.stdout + "\n" + proc.stderr
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(" ".join(cmd) + "\n\n" + out)
    # Blender returns 0 even when the Python script raises; detect tracebacks explicitly
    if proc.returncode != 0 or "Traceback (most recent call last)" in out:
        tail = "\n".join(out.strip().splitlines()[-40:])
        raise BlenderError(f"Blender failed ({script}):\n{tail}")
    return out, dt
