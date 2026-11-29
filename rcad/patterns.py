"""Patterns: where the copies of a step's change go (in a row or grid, or around an axis)."""
from __future__ import annotations

import numpy as np
from build123d import Axis, Location

AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
DIRECTIONS = [("x", "X"), ("-x", "−X"), ("y", "Y"), ("-y", "−Y"), ("z", "Z"), ("-z", "−Z")]


def new_pattern(kind: str = "linear", axis_point=None, axis_dir=None) -> dict:
    """A pattern's settings, as stored on its feature. With axis_point/axis_dir (a picked round edge
    or face), a circular pattern turns about that axis; otherwise about a world axis through 0."""
    return {"type": kind, "dir": "x", "count": 3, "spacing": 10.0, "dir2": "none", "count2": 2, "spacing2": 10.0,
            "axis": "picked" if axis_dir is not None else "z", "axis_point": list(axis_point or (0.0, 0.0, 0.0)),
            "axis_dir": list(axis_dir or (0.0, 0.0, 1.0)), "count_c": 6, "angle": 360.0}


def uses_axis_step(p: dict) -> bool:
    """True if the pattern runs along (or turns about) a construction axis step (Feature.datum_ref)."""
    if p["type"] == "linear":
        return "ref" in (p["dir"].lstrip("-"), p["dir2"].lstrip("-"))
    return p["axis"] == "ref"


def direction(name: str, p: dict | None = None) -> np.ndarray:
    sign = -1.0 if name.startswith("-") else 1.0
    if name.lstrip("-") == "ref":  # along the axis step: the kernel puts where it is in ref_dir
        d = np.asarray(p["ref_dir"], float)
        return sign * d / np.linalg.norm(d)
    return sign * np.asarray(AXES[name.lstrip("-")])


def axis(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(point, unit direction) a circular pattern turns about."""
    if p["axis"] == "ref":
        d = np.asarray(p["ref_dir"], float)
        return np.asarray(p["ref_point"], float), d / np.linalg.norm(d)
    if p["axis"] == "picked":
        d = np.asarray(p["axis_dir"], float)
        return np.asarray(p["axis_point"], float), d / np.linalg.norm(d)
    return np.zeros(3), np.asarray(AXES[p["axis"]])


def places(p: dict) -> list:
    """Where each copy goes (not the original): ("move", vector) or ("turn", point, direction, degrees)."""
    if p["type"] == "linear":
        n1 = max(1, int(p["count"]))
        n2 = max(1, int(p["count2"])) if p["dir2"] != "none" else 1
        d1 = direction(p["dir"], p) * p["spacing"]
        d2 = direction(p["dir2"], p) * p["spacing2"] if p["dir2"] != "none" else np.zeros(3)
        return [("move", a * d1 + b * d2) for b in range(n2) for a in range(n1) if (a, b) != (0, 0)]
    n = max(1, int(p["count_c"]))
    total = float(p["angle"])
    full = abs(abs(total) - 360.0) < 1e-9
    step = total / n if full else (total / (n - 1) if n > 1 else 0.0)
    point, d = axis(p)
    return [("turn", point, d, k * step) for k in range(1, n)]


def place(shape, where):
    """`shape` moved to one place of the pattern."""
    if where[0] == "move":
        return shape.moved(Location(tuple(map(float, where[1]))))
    _, point, d, deg = where
    return shape.rotate(Axis(tuple(map(float, point)), tuple(map(float, d))), deg)


def describe(p: dict, steps: list, unit=None, axis_step: int = -1) -> str:
    of = ", ".join(f"#{s}" for s in steps) or "nothing"
    if p["type"] == "linear":
        counts = f"{int(p['count'])}" + (f" x {int(p['count2'])}" if p["dir2"] != "none" else "")
        return f"Pattern {counts} of {of}"
    around = {"picked": "its axis", "ref": f"axis #{axis_step}"}.get(p["axis"], p["axis"].upper())
    return f"Pattern {int(p['count_c'])} around {around} of {of}"
