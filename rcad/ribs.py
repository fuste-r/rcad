"""Ribs and lettering, the shapes they add to (or, for lettering, cut from) the part.

A rib is drawn as a line in a sketch across a gap in the part (a bracket's inside corner, between two
walls): it fills the gap on one side of the line, out to the part, in the sketch's plane, and is as
thick as asked, half on each side of the plane. The line may stop short of the walls or run into
them: it is carried on past its ends until it meets the part. Each line of the sketch makes a rib.

Lettering is text on a face of the part, raised or cut in: on a flat face it lies flat, its middle on
the face's middle (moved by Across and Up), upright on an upright face; on the outside of a round face
(a rod, a knob) it goes round it, each letter turned to face out, its middle at Turn degrees round
from the front."""
from __future__ import annotations

import math

import numpy as np
from build123d import Compound, Plane, Pos, Rectangle, Rot, Solid, Vector

from . import threads
from .sketch import FONTS, text_outline

GAP = 1e-3  # how wide the cut is that splits the gap along a rib's line (mm)


def rib_faces(part, plane: Plane, a, b) -> list:
    """The gap (as faces on `plane`) that the line a-b (plane coordinates) closes off against the part:
    the empty space in the plane next to the line, closed in by the part and the line, not open to the
    outside."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < 1e-6:
        raise ValueError("a rib's line has no length")
    big = 4 * part.bounding_box().diagonal + 4 * float(np.linalg.norm(b - a))
    sheet = plane * Rectangle(big, big)
    section = part & sheet
    if not section.faces():
        raise ValueError("the sketch's plane doesn't cut through the part")
    empty = sheet - section
    d = (b - a) / np.linalg.norm(b - a)
    p, q = a - d * big, b + d * big  # (on past its ends, to meet the walls)
    mid = (p + q) / 2
    cut = plane * (Pos(mid[0], mid[1]) * Rot(0, 0, math.degrees(math.atan2(d[1], d[0])))
                   * Rectangle(float(np.linalg.norm(q - p)), GAP))
    pieces = (empty - cut).faces()
    on = plane.from_local_coords(Vector(*((a + b) / 2), 0))
    edge = big / 2 * 0.99
    found = []
    for f in pieces:
        if any(max(abs(v.X), abs(v.Y)) > edge for v in (plane.to_local_coords(x) for x in f.vertices())):
            continue  # (open to the outside)
        if f.distance_to(on) < 10 * GAP:
            found.append(f)
    if not found:
        raise ValueError("the line doesn't close off a gap against the part (draw it across an inside corner, "
                         "or from wall to wall)")
    return found


def rib_solid(part, plane: Plane, lines, thickness: float):
    """The ribs of the sketch lines (pairs of plane points), `thickness` thick about the plane."""
    if thickness <= 0:
        raise ValueError("the thickness must be more than zero")
    if part is None:
        raise ValueError("a rib needs a part to fill against")
    n = np.asarray(tuple(plane.z_dir), float)
    solids = []
    for a, b in lines:
        for f in rib_faces(part, plane, a, b):
            start = f.moved(Pos(*(n * (-thickness / 2))))
            solids.append(Solid.extrude(start, Vector(*(n * thickness))))
    if not solids:
        raise ValueError("draw the rib as a line in the sketch")
    return solids[0] if len(solids) == 1 else Compound(solids)


# -- lettering
def new_lettering(text: str = "rCad") -> dict:
    return {"text": text, "size": 8.0, "depth": 1.0, "cut": False, "font": "sans", "style": "bold",
            "dx": 0.0, "dy": 0.0, "turn": 0.0}


def describe(t: dict, unit=None) -> str:
    fmt = (lambda v: unit.fmt(v)) if unit else (lambda v: f"{v:g} mm")
    way = "cut" if t.get("cut") else "raised"
    return f'Lettering "{t.get("text", "")}" {fmt(float(t.get("size", 0)))}, {way} {fmt(float(t.get("depth", 0)))}'


def _letters(t: dict) -> list:
    """The letters as faces on a local plane, their middle at 0, 0."""
    if t.get("font") not in FONTS:
        raise ValueError(f"unknown font {t.get('font')!r}")
    if float(t.get("size", 0)) <= 0:
        raise ValueError("the letters' size must be more than zero")
    faces = text_outline(str(t.get("text", "")), float(t["size"]), t["font"], t.get("style", "regular"))
    if not faces:
        raise ValueError("type the text")
    box = Compound(faces).bounding_box()
    c = box.center()
    return [f.translate((-c.X, -c.Y, 0)) for f in faces]


def face_frame(face) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A flat face's middle and the way its letters run (x), up (y) and out (n): upright on an upright
    face, along X on one lying flat."""
    c = np.asarray(tuple(face.center()), float)
    n = np.asarray(tuple(face.normal_at(face.center())), float)
    n /= np.linalg.norm(n)
    if abs(n[2]) > 0.9:
        x = np.array([1.0, 0.0, 0.0]) - n[0] * n
        x = x if np.linalg.norm(x) > 1e-6 else np.array([0.0, 1.0, 0.0])
        if n[2] < 0:
            x = -x  # (read from below)
    else:
        x = np.cross([0.0, 0.0, 1.0], n)
    x /= np.linalg.norm(x)
    return c, x, np.cross(n, x), n


def lettering_solid(face, t: dict):
    """The letters on `face` (see the module's docstring), as solids reaching `depth` out of it (raised)
    or into it (cut), and a little the other way so they meet the face cleanly."""
    depth = float(t.get("depth", 0))
    if depth <= 0:
        raise ValueError("the depth must be more than zero")
    letters = _letters(t)
    way = -1.0 if t.get("cut") else 1.0
    kind = face.geom_type.name
    out = []
    if kind == "PLANE":
        c, x, y, n = face_frame(face)
        origin = c + x * float(t.get("dx", 0)) + y * float(t.get("dy", 0)) - n * way * 0.01
        pl = Plane(origin=tuple(origin), x_dir=tuple(x), z_dir=tuple(n))
        for f in letters:
            out.append(Solid.extrude(pl * f, Vector(*(n * way * (depth + 0.01)))))
    elif kind == "CYLINDER":
        rd = threads.Round(face)
        if not rd.external:
            raise ValueError("lettering goes on a flat face or round the outside of a rod")
        u = rd.dir
        mid_t = (rd.t0 + rd.t1) / 2
        if (u[2] < -1e-6 or abs(u[2]) <= 1e-6 and (u[1] < -1e-6 or abs(u[1]) <= 1e-6 and u[0] < 0)):
            u, mid_t = -u, -mid_t  # (the axis either way: the letters' up is up, or +Y, +X for a rod lying down)
        front = np.array([0.0, -1.0, 0.0]) - (np.array([0.0, -1.0, 0.0]) @ u) * u
        if np.linalg.norm(front) < 1e-6:
            front = np.array([1.0, 0.0, 0.0]) - (np.array([1.0, 0.0, 0.0]) @ u) * u
        a = front / np.linalg.norm(front)
        b = np.cross(u, a)
        mid_t += float(t.get("dy", 0))
        start = math.radians(float(t.get("turn", 0)))
        for f in letters:
            box = f.bounding_box()
            cx, cy = (box.min.X + box.max.X) / 2, (box.min.Y + box.max.Y) / 2
            theta = start + cx / rd.r  # (left to right as you look at it)
            radial = math.cos(theta) * a + math.sin(theta) * b
            tangent = np.cross(u, radial)
            half = max(abs(box.min.X - cx), abs(box.max.X - cx))
            sag = rd.r - math.sqrt(max(rd.r ** 2 - half ** 2, 0.0))  # (how far the face falls away under it)
            back = sag + 0.01 if way > 0 else 0.01
            origin = rd.origin + u * (mid_t + cy) + radial * (rd.r - way * back)
            pl = Plane(origin=tuple(origin), x_dir=tuple(tangent), z_dir=tuple(radial))
            reach = depth + back + (sag if way < 0 else 0.0)
            out.append(Solid.extrude(pl * f.translate((-cx, -cy, 0)), Vector(*(radial * way * reach))))
    else:
        raise ValueError("lettering goes on a flat face or round the outside of a rod")
    return out[0] if len(out) == 1 else Compound(out)
