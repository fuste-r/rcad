"""Construction planes and axes: steps in the history that place a plane or an axis (from faces,
edges or the world planes) for later steps to use: a sketch on the plane, a pattern along or
around the axis, a revolve about it. They follow the faces and edges they were made from.

A plane step's settings (Feature.datum):
    {"what": "plane", "type": "offset" | "angle" | "mid", "base": "XY" | "XZ" | "YZ" | "face" | "step",
     "dist": mm, "angle": degrees, "flip": bool, "at": {"origin", "xdir", "normal"} once built}
    offset: `dist` along the base's normal (the world plane, the face in ref_sigs, or the plane step
            datum_ref); angle: turned by `angle` about the straight edge in ref_sigs, from the base;
    mid:    halfway between the two flat faces in ref_sigs (if they meet: the plane that halves
            the angle between them).
An axis step's: {"what": "axis", "type": "round" | "edge" | "faces" | "centres", "flip": bool,
    "at": {"point", "dir"}}: the axis of a round edge or face, along a straight edge, where two
    flat faces meet, or through the centres of two round edges.
"""
from __future__ import annotations

import math

import numpy as np

from . import refs

WORLD = {"XY": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), "XZ": ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
         "YZ": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))}  # name -> (normal, x direction), as standard_plane


def new_plane(kind: str = "offset", base: str = "XY") -> dict:
    return {"what": "plane", "type": kind, "base": base, "dist": 10.0 if kind == "offset" else 0.0,
            "angle": 45.0, "flip": False, "at": None}


def new_axis(kind: str) -> dict:
    return {"what": "axis", "type": kind, "flip": False, "at": None}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("the direction is undefined")
    return v / n


def x_dir(normal, prefer=None) -> np.ndarray:
    """An in-plane direction for a plane with this normal (`prefer` projected onto it if it can be)."""
    n = _unit(normal)
    for want in ([prefer] if prefer is not None else []) + [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]:
        p = np.asarray(want, float) - float(np.dot(want, n)) * n
        if np.linalg.norm(p) > 1e-3:
            return _unit(p)
    return _unit(np.cross((0.0, 0.0, 1.0), n))


def _turn(v, axis, deg) -> np.ndarray:
    """v turned by deg about the unit axis (Rodrigues)."""
    k, a = _unit(axis), math.radians(deg)
    v = np.asarray(v, float)
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * float(np.dot(k, v)) * (1 - math.cos(a))


def _flat(face, what):
    if face.geom_type.name != "PLANE":
        raise ValueError(f"{what} is no longer flat")
    return refs._vec(face.center()), _unit(refs._vec(face.normal_at()))


def plane_frame(at: dict) -> tuple:
    """(origin, x direction, normal) of a built plane, as arrays."""
    return tuple(np.asarray(at[k], float) for k in ("origin", "xdir", "normal"))


def build(part, d: dict, sigs: list, base_at: dict | None) -> list:
    """Place the plane or axis on `part` (the model at that step): sets d["at"] and returns the
    signatures of what it was made from, found again (to follow them). `base_at` is the "at" of
    the plane step it is offset from (base "step")."""
    topo = refs.Topology(part) if part is not None and sigs else None
    found = []

    def face(k, what):
        if topo is None or k >= len(sigs):
            raise ValueError(f"{what} is missing")
        f = refs.resolve_any_face(topo, sigs[k], what)
        found.append(refs.face_signature(topo, f))
        return f

    def point(k, what):
        if topo is None or k >= len(sigs):
            raise ValueError(f"{what} is missing")
        v = refs.resolve_vertex(topo, sigs[k], what)
        found.append(refs.vertex_signature(topo, v))
        return refs._vec(v)

    def edge(k, what):
        if topo is None or k >= len(sigs):
            raise ValueError(f"{what} is missing")
        e = refs.resolve_edge(topo, sigs[k], what)
        found.append(refs.edge_signature(topo, e))
        return e

    if d["what"] == "plane" and d["type"] == "points":  # through three corners
        a, b, c = (point(k, f"point {k + 1} of 3") for k in range(3))
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            raise ValueError("the three points are in a line")
        normal = _unit(n)
        if d.get("flip"):
            normal = -normal
        d["at"] = {"origin": ((a + b + c) / 3).tolist(), "xdir": x_dir(normal, b - a).tolist(),
                   "normal": normal.tolist()}
        return found
    if d["what"] == "plane":
        if d["base"] == "step":
            if base_at is None:
                raise ValueError("the plane it is placed from is gone or failed")
            o0, x0, n0 = plane_frame(base_at)
        elif d["base"] == "face" and d["type"] != "mid":
            o0, n0 = _flat(face(0, "its face"), "its face")
            x0 = None
        else:
            n0, x0 = map(np.asarray, WORLD.get(d["base"], WORLD["XY"]))
            o0 = np.zeros(3)
        if d["type"] == "offset":
            origin, normal, xd = o0 + float(d["dist"]) * n0, n0, x0
        elif d["type"] == "angle":
            k = len(found)
            e = edge(k, "its edge")
            line = refs._line_dir(e)
            if line is None:
                raise ValueError("its edge is not straight")
            if abs(float(np.dot(line, n0))) > 1e-6:
                raise ValueError("its edge doesn't lie along the plane it is turned from")
            origin = refs._vec(e @ 0.5)
            normal = _unit(_turn(n0, line, float(d["angle"])))
            xd = line
        elif d["type"] == "mid":
            (c1, n1), (c2, n2) = (_flat(face(k, f"face {k + 1} of 2"), f"face {k + 1} of 2") for k in (0, 1))
            s = 1.0 if float(np.dot(n1, n2)) > 1e-9 else -1.0  # same way: the plane between; else the bisector
            k = n1 + s * n2
            if np.linalg.norm(k) < 1e-9:
                raise ValueError("the two faces are the same plane")
            rhs = float(np.dot(n1, c1)) + s * float(np.dot(n2, c2))
            normal = _unit(k)
            rhs /= float(np.linalg.norm(k))
            mid = (c1 + c2) / 2
            origin = mid + (rhs - float(np.dot(normal, mid))) * normal
            xd = None
        else:
            raise ValueError(f"unknown plane type {d['type']!r}")
        if d.get("flip"):
            normal = -normal
        xd = x_dir(normal, xd)
        d["at"] = {"origin": origin.tolist(), "xdir": xd.tolist(), "normal": normal.tolist()}
        return found
    if d["type"] == "round":
        sig = sigs[0] if sigs else {}
        if sig.get("kind") == "edge":
            circle = refs._circle(edge(0, "its round edge"))
            if circle is None:
                raise ValueError("its edge is no longer round")
            point, direction = circle[0], circle[1]
        else:
            point, direction = _round_axis(face(0, "its round face"))
    elif d["type"] == "edge":
        e = edge(0, "its edge")
        direction = refs._line_dir(e)
        if direction is None:
            raise ValueError("its edge is not straight")
        point = refs._vec(e @ 0.5)
    elif d["type"] == "faces":
        (c1, n1), (c2, n2) = (_flat(face(k, f"face {k + 1} of 2"), f"face {k + 1} of 2") for k in (0, 1))
        cross = np.cross(n1, n2)
        if np.linalg.norm(cross) < 1e-6:
            raise ValueError("the two faces are parallel: they don't meet in a line")
        direction = _unit(cross)
        # the point on the line nearest the faces' middle
        a = np.array([n1, n2, direction])
        b = np.array([np.dot(n1, c1), np.dot(n2, c2), np.dot(direction, (c1 + c2) / 2)])
        point = np.linalg.solve(a, b)
    elif d["type"] == "points":
        a, b = (point(k, f"point {k + 1} of 2") for k in range(2))
        if np.linalg.norm(b - a) < 1e-9:
            raise ValueError("the two points are the same")
        point_, direction = (a + b) / 2, _unit(b - a)
        d["at"] = {"point": point_.tolist(), "dir": (-direction if d.get("flip") else direction).tolist()}
        return found
    elif d["type"] == "centres":
        cs = []
        for k in (0, 1):
            circle = refs._circle(edge(k, f"round edge {k + 1} of 2"))
            if circle is None:
                raise ValueError(f"round edge {k + 1} of 2 is no longer round")
            cs.append(circle[0])
        if np.linalg.norm(cs[1] - cs[0]) < 1e-6:
            raise ValueError("the two round edges have the same centre")
        point, direction = (cs[0] + cs[1]) / 2, _unit(cs[1] - cs[0])
    else:
        raise ValueError(f"unknown axis type {d['type']!r}")
    if d.get("flip"):
        direction = -direction
    d["at"] = {"point": np.asarray(point, float).tolist(), "dir": np.asarray(direction, float).tolist()}
    return found


def _round_axis(face):
    """(point, direction) of a cylinder's or cone's axis (from its circular edges)."""
    circles = [c for c in (refs._circle(e) for e in face.edges()) if c is not None]
    if not circles:
        raise ValueError("its face is not round")
    return circles[0][0], circles[0][1]


def describe(d: dict, unit) -> str:
    if d["what"] == "axis":
        return {"round": "Axis of a round face", "edge": "Axis along an edge", "faces": "Axis where 2 faces meet",
                "centres": "Axis through 2 centres", "points": "Axis through 2 points"}.get(d["type"], "Axis")
    if d["type"] == "points":
        return "Plane through 3 points"
    base = {"face": "a face", "step": "a plane"}.get(d["base"], d["base"])
    if d["type"] == "offset":
        return f"Plane {unit.fmt(d['dist'])} from {base}"
    if d["type"] == "angle":
        return f"Plane at {d['angle']:g}° to {base}"
    return "Plane midway between 2 faces"
