"""A sketch drawn on a flat face of the part goes where that face goes: its step keeps the face's signature
(Feature.ref_sigs, see refs) and every rebuild finds the face again and moves the sketch's plane with it."""
from __future__ import annotations

import numpy as np
from build123d import GeomType, Vector

from .refs import RefError, Topology, _face_alike, face_signature, resolve_face
from .sketch import SketchPlane

ON = 1e-4  # mm


def _unit(v) -> np.ndarray:
    v = np.asarray(tuple(v), float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def signature(part, face) -> dict:
    return face_signature(Topology(part), face)


def face_under(part, sketch) -> dict | None:
    """The signature of the flat face of the part that the sketch lies on (looking out of it): the one under
    its middle, or else the nearest in its plane. None if it lies on none."""
    if part is None:
        return None
    pl = sketch.plane
    n, o = _unit(pl.normal), np.asarray(pl.origin, float)
    drawn = np.asarray(sketch.points or [(0.0, 0.0)], float)
    at = np.asarray(pl.to3d(*((drawn.min(0) + drawn.max(0)) / 2)), float)
    best = None
    for f in part.faces():
        if f.geom_type != GeomType.PLANE or float(_unit(f.normal_at()) @ n) < 1 - 1e-6:
            continue
        c = np.asarray(tuple(f.center()), float)
        if abs(float((c - o) @ n)) > ON:
            continue
        far = float(f.distance_to(Vector(*at)))
        if best is None or far < best[0]:
            best = far, f
    return None if best is None else signature(part, best[1])


def follow(plane: SketchPlane, sig: dict, part) -> tuple[SketchPlane, dict]:
    """Where the sketch plane is now that its face is where it is on `part`, and the face's new signature.
    A face that is the same but elsewhere takes the sketch along; one that has changed size or outline only
    moves it in or out, so that what is drawn stays where it is across the face. Raises ValueError."""
    if part is None:
        raise ValueError("the face it is on is gone: there is no model before it")
    topo = Topology(part)
    try:
        face = resolve_face(topo, sig, "the face it is on")
    except RefError as e:
        raise ValueError(f"{e}. Right-click it → Stay where it is, to keep the sketch without the face") from None
    now = face_signature(topo, face)
    n = _unit(face.normal_at())
    moved = np.asarray(now["center"], float) - np.asarray(sig["center"], float)
    if not _face_alike(topo, sig, face):
        moved = n * float(moved @ n)
    origin, x, old = (np.asarray(v, float) for v in (plane.origin, plane.xdir, plane.normal))
    if np.linalg.norm(moved) < 1e-9 and float(_unit(old) @ n) > 1 - 1e-12:
        return plane, now
    x = _unit(x - n * float(x @ n))
    return SketchPlane(*(tuple(map(float, v)) for v in (origin + moved, x, n))), now
