"""Colouring the model's faces by their angle to a direction, to check it can be made:

Draft (for moulding and casting): how far each face leans from the direction the part is pulled out of
its mould. A face leaning toward the pull by at least the draft asked for comes out cleanly (green);
one leaning away from it is an undercut for that half of the mould (red); one about square to the
pull, less than the draft either way, needs draft adding (yellow).

Overhang (for 3D printing): how far each downward-facing face leans from upright as it is printed.
Leaning further than the printer can bridge (45° from upright, say) it needs support (red); faces
resting on the build plate (the lowest flat faces) are fine (blue); the rest prints as it is.

Works on the triangles the view draws (their own outward normals), so curved faces shade by part."""
from __future__ import annotations

import numpy as np

KINDS = {"draft": "Draft", "overhang": "Overhang"}
DIRECTIONS = [("+z", "+Z"), ("-z", "−Z"), ("+y", "+Y"), ("-y", "−Y"), ("+x", "+X"), ("-x", "−X")]

COLOURS = {
    "good": (0.25, 0.72, 0.35),  # draft enough toward the pull / prints as it is
    "needs": (0.95, 0.78, 0.15),  # needs draft
    "bad": (0.88, 0.22, 0.2),  # undercut / needs support
    "bed": (0.3, 0.5, 0.9),  # on the build plate
    "plain": (0.72, 0.74, 0.76),  # (overhang: faces facing up or sideways)
}
WORDS = {
    "draft": [("good", "Draft enough"), ("needs", "Needs draft"), ("bad", "Undercut")],
    "overhang": [("plain", "Prints as it is"), ("bad", "Needs support"), ("bed", "On the build plate")],
}


def direction(key: str) -> np.ndarray:
    """"+z", "-x"… as a unit vector."""
    v = np.zeros(3)
    v["xyz".index(key[-1])] = -1.0 if key.startswith("-") else 1.0
    return v


def tri_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    tri = np.asarray(verts, float)[np.asarray(tris, np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def tri_areas(verts, tris) -> np.ndarray:
    tri = np.asarray(verts, float)[np.asarray(tris, np.int64)]
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2


def draft_angles(normals: np.ndarray, pull) -> np.ndarray:
    """Degrees each face leans toward the pull (negative: away from it): 0 for a wall along the
    pull (no draft), 90 for a face looking straight along it."""
    pull = np.asarray(pull, float) / np.linalg.norm(pull)
    return np.degrees(np.arcsin(np.clip(normals @ pull, -1.0, 1.0)))


def classify(kind: str, verts, tris, pull, angle: float, tol: float = 0.05) -> np.ndarray:
    """A class name ("good", "needs", "bad", "bed", "plain") for each triangle."""
    n = tri_normals(verts, tris)
    a = draft_angles(n, pull)
    out = np.empty(len(n), object)
    if kind == "draft":
        out[:] = "needs"
        out[a >= angle - 1e-6] = "good"
        out[a <= -angle + 1e-6] = "bad"
        return out
    # overhang: pull is "up" as printed; a downward face tilted θ from upright has n·down = sin θ
    out[:] = "plain"
    down = -a  # degrees each face leans toward down
    out[down > 90.0 - angle + 1e-6] = "bad"
    tri = np.asarray(verts, float)[np.asarray(tris, np.int64)]
    up = np.asarray(pull, float) / np.linalg.norm(pull)
    height = tri @ up  # (m, 3) each corner's height
    floor = height.min() if len(height) else 0.0
    on_bed = (down > 89.9) & (np.abs(height - floor).max(axis=1) <= tol)
    out[on_bed] = "bed"
    return out


def colours(classes: np.ndarray) -> np.ndarray:
    """(m, 3) float32 RGB for each triangle's class."""
    table = {k: np.array(v, np.float32) for k, v in COLOURS.items()}
    rgb = np.empty((len(classes), 3), np.float32)
    for k, v in table.items():
        rgb[classes == k] = v
    return rgb


def face_report(classes: np.ndarray, tri_face, areas: np.ndarray, kind: str) -> dict:
    """{class: number of faces} counting a face by the class most of its area is in, and
    {class: area in mm²} — the numbers the tool reports."""
    tri_face = np.asarray(tri_face, int)
    faces: dict[str, int] = {}
    area: dict[str, float] = {}
    for k in {c for c, _w in WORDS[kind]} | set(classes.tolist()):
        on = classes == k
        area[k] = float(areas[on].sum())
    if len(tri_face):
        for f in np.unique(tri_face):
            on = tri_face == f
            ks, inv = np.unique(classes[on], return_inverse=True)
            weight = np.bincount(inv, weights=areas[on])
            k = ks[int(np.argmax(weight))]
            faces[k] = faces.get(k, 0) + 1
    return {"faces": faces, "area": area}


def summary(kind: str, report: dict) -> str:
    """One line: how many faces are in each class (the ones that need work first)."""
    faces = report["faces"]
    parts = []
    for k, word in WORDS[kind]:
        n = faces.get(k, 0)
        if n:
            parts.append(f"{word}: {n} face{'s' if n != 1 else ''}")
    worst = faces.get("bad", 0) + (faces.get("needs", 0) if kind == "draft" else 0)
    head = "✓ " if not worst else "⚠ "
    return head + ("; ".join(parts) if parts else "no faces")
