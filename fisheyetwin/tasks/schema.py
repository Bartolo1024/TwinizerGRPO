"""Solver output schema and validation.

{
  "homographies": {"cam_000_f00": [[h00,h01,h02],[h10,h11,h12],[h20,h21,h22]], ...},   # optional
  "floorplan": {"boxes": [{"center": [x, y], "size": [w, l], "yaw": rad, "height": h?}, ...]},  # optional
  "meta": {...}                                                                         # optional, free-form
}
Both parts are optional (partial outputs are allowed) but at least one must be present.
Image keys must look like ``cam_XXX_fYY``. All numbers must be finite.
"""

from __future__ import annotations

import math

import jsonschema

NUM = {"type": "number"}
ROW3 = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}
MAT3 = {"type": "array", "items": ROW3, "minItems": 3, "maxItems": 3}

SOLUTION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "FisheyeTwin solver output",
    "type": "object",
    "properties": {
        "homographies": {
            "type": "object",
            "propertyNames": {"pattern": r"^cam_\d{3}_f\d{2}$"},
            "additionalProperties": MAT3,
        },
        "floorplan": {
            "type": "object",
            "properties": {
                "boxes": {
                    "type": "array",
                    "maxItems": 500,
                    "items": {
                        "type": "object",
                        "properties": {
                            "center": {"type": "array", "items": NUM, "minItems": 2, "maxItems": 2},
                            "size": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0},
                                     "minItems": 2, "maxItems": 2},
                            "yaw": NUM,
                            "height": {"type": "number", "exclusiveMinimum": 0},
                        },
                        "required": ["center", "size", "yaw"],
                    },
                }
            },
            "required": ["boxes"],
        },
        "meta": {"type": "object"},
    },
    "anyOf": [{"required": ["homographies"]}, {"required": ["floorplan"]}],
    "additionalProperties": False,
}

_VALIDATOR = jsonschema.Draft202012Validator(SOLUTION_SCHEMA)


def _all_finite(x) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        return math.isfinite(x)
    if isinstance(x, (list, tuple)):
        return all(_all_finite(v) for v in x)
    return True


def validate_solution(sol) -> tuple[bool, list[str]]:
    """Returns (valid, error messages)."""
    if not isinstance(sol, dict):
        return False, ["solution must be a JSON object"]
    errors = [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in _VALIDATOR.iter_errors(sol)]
    if errors:
        return False, errors[:20]
    for k, H in sol.get("homographies", {}).items():
        if not _all_finite(H):
            errors.append(f"homographies/{k}: non-finite value")
    for i, b in enumerate(sol.get("floorplan", {}).get("boxes", [])):
        if not (_all_finite(b["center"]) and _all_finite(b["size"]) and _all_finite(b["yaw"])):
            errors.append(f"floorplan/boxes/{i}: non-finite value")
    return not errors, errors
