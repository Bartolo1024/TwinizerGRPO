"""Completion parser.

Accepted: optional ``<think>...</think>`` block, then free text containing a JSON object. The LAST
top-level JSON object that parses is the answer; it must then match the mode's schema. Anything
else (no JSON, unclosed/multiple think blocks, schema mismatch, non-finite numbers) is a format
failure. Returns (answer | None, info).
"""

from __future__ import annotations

import json
import math
import re

THINK = re.compile(r"<think>(.*?)</think>", re.S)


def _json_objects(text: str) -> list[tuple[int, int, object]]:
    dec = json.JSONDecoder()
    found, i = [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return found
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        found.append((i, end, obj))
        i = end  # skip nested objects: only top-level ones count


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def validate(obj, mode: str, frame: str = "image_up") -> tuple[dict | None, str | None]:
    if not isinstance(obj, dict):
        return None, "not an object"
    if mode == "points":
        pts = obj.get("points")
        if not isinstance(pts, list) or len(pts) != 4:
            return None, "points must be a list of 4"
        out = {}
        for p in pts:
            if not isinstance(p, dict) or set(p) != {"id", "x", "y"}:
                return None, "each point needs exactly id, x, y"
            pid = p["id"]
            if isinstance(pid, bool) or not isinstance(pid, int) or pid not in (1, 2, 3, 4) or pid in out:
                return None, "ids must be 1..4, each once"
            x, y = _num(p["x"]), _num(p["y"])
            if x is None or y is None or abs(x) > 1e3 or abs(y) > 1e3:
                return None, "x, y must be finite numbers (|v| <= 1000 m)"
            out[pid] = (x, y)
        return {"points": [list(out[i]) for i in (1, 2, 3, 4)]}, None
    if mode == "pose":
        if set(obj) != {"tilt_deg", "roll_deg"}:
            return None, "pose needs exactly tilt_deg, roll_deg"
        t, r = _num(obj["tilt_deg"]), _num(obj["roll_deg"])
        if t is None or r is None:
            return None, "tilt_deg, roll_deg must be finite numbers"
        lim_t = (-89.0, 89.0) if frame == "image_up" else (0.0, 89.0)
        lim_r = 89.0 if frame == "image_up" else 180.0
        if not (lim_t[0] <= t <= lim_t[1]) or abs(r) > lim_r:
            return None, f"angles out of range (tilt in {lim_t}, |roll| <= {lim_r})"
        return {"tilt_deg": t, "roll_deg": r}, None
    raise ValueError(mode)


def parse_completion(text: str, mode: str, frame: str = "image_up") -> tuple[dict | None, dict]:
    info = {"has_think": False, "error": None}
    if not isinstance(text, str):
        return None, {**info, "error": "not a string"}
    n_open, n_close = text.count("<think>"), text.count("</think>")
    if n_open > 1 or n_close > 1 or n_open != n_close:
        return None, {**info, "error": "malformed <think> block"}
    if n_open:
        m = THINK.search(text)
        if m is None or text[: m.start()].strip():
            return None, {**info, "error": "<think> block must come first"}
        info["has_think"] = True
        text = text[m.end():]
    objs = _json_objects(text)
    if not objs:
        return None, {**info, "error": "no JSON object"}
    ans, err = validate(objs[-1][2], mode, frame)
    info["error"] = err
    return ans, info
