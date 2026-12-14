"""Generic solver interface: ``solve(scene_dir) -> solution dict`` (see tasks/schema.py).

A VLM-based solver only needs to implement :class:`Solver` and register itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class Solver(Protocol):
    name: str

    def solve(self, scene_dir: str | Path) -> dict: ...


def get_solver(name: str, cfg: dict, **kw) -> Solver:
    if name == "oracle":
        from .oracle import OracleSolver
        return OracleSolver(cfg, **kw)
    if name == "baseline":
        from .baseline import BaselineSolver
        return BaselineSolver(cfg, **kw)
    raise ValueError(f"unknown solver '{name}'")
