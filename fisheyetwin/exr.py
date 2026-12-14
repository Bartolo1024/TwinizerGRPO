"""Minimal OpenEXR I/O (pure numpy): single-part scanline images, NO_COMPRESSION, FLOAT channels.

Enough for depth maps; avoids a dependency on OpenEXR bindings (the OpenCV pip wheels ship
without an EXR codec). Files written here open in Blender and other EXR viewers.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_MAGIC = 20000630


def _attr(name: str, typ: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data


def write_exr(path: str | Path, image: np.ndarray, channels: list[str] | None = None) -> None:
    """Write (H, W) or (H, W, C) float32 data. Default channel names: Y / RGB / RGBA."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
    h, w, c = img.shape
    if channels is None:
        channels = {1: ["Y"], 3: ["R", "G", "B"], 4: ["R", "G", "B", "A"]}[c]
    order = sorted(range(c), key=lambda i: channels[i])  # EXR stores channels alphabetically
    chlist = b"".join(channels[i].encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1) for i in order) + b"\0"
    header = b"".join([
        _attr("channels", "chlist", chlist),
        _attr("compression", "compression", b"\0"),
        _attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)),
        _attr("displayWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)),
        _attr("lineOrder", "lineOrder", b"\0"),
        _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)),
        _attr("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]) + b"\0"
    pre = struct.pack("<ii", _MAGIC, 2) + header
    line_bytes = w * c * 4
    start = len(pre) + 8 * h
    offsets = np.arange(h, dtype=np.uint64) * np.uint64(8 + line_bytes) + np.uint64(start)
    planar = np.ascontiguousarray(img[:, :, order].transpose(0, 2, 1)).astype("<f4")  # (h, c, w)
    blocks = bytearray()
    for y in range(h):
        blocks += struct.pack("<ii", y, line_bytes) + planar[y].tobytes()
    Path(path).write_bytes(pre + offsets.astype("<u8").tobytes() + bytes(blocks))


def read_exr(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read an uncompressed FLOAT/HALF scanline EXR. Returns ((H, W, C) float32, channel names)."""
    buf = Path(path).read_bytes()
    magic, version = struct.unpack_from("<ii", buf, 0)
    if magic != _MAGIC:
        raise ValueError("not an EXR file")
    pos = 8
    attrs = {}
    while buf[pos] != 0:
        e = buf.index(b"\0", pos)
        name = buf[pos:e].decode()
        e2 = buf.index(b"\0", e + 1)
        typ = buf[e + 1:e2].decode()
        size = struct.unpack_from("<i", buf, e2 + 1)[0]
        attrs[name] = (typ, buf[e2 + 5:e2 + 5 + size])
        pos = e2 + 5 + size
    pos += 1
    if attrs["compression"][1][0] != 0:
        raise ValueError("only uncompressed EXR files are supported by this reader")
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    ch, chdata, p = [], attrs["channels"][1], 0
    while chdata[p] != 0:
        e = chdata.index(b"\0", p)
        ptype = struct.unpack_from("<i", chdata, e + 1)[0]
        ch.append((chdata[p:e].decode(), ptype))
        p = e + 1 + 16
    sizes = {1: 2, 2: 4}
    offsets = np.frombuffer(buf, dtype="<u8", count=h, offset=pos)
    out = np.zeros((h, w, len(ch)), np.float32)
    for row, off in enumerate(offsets):
        y, _n = struct.unpack_from("<ii", buf, int(off))
        q = int(off) + 8
        for ci, (_name, ptype) in enumerate(ch):
            dt = {1: "<f2", 2: "<f4"}[ptype]
            out[y - y0, :, ci] = np.frombuffer(buf, dtype=dt, count=w, offset=q)
            q += w * sizes[ptype]
    return out, [c[0] for c in ch]


def read_depth(path: str | Path) -> np.ndarray:
    img, _ = read_exr(path)
    return img[..., 0]
