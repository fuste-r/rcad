"""Holes for metric screws: ISO sizes, the cutter shape, and placing a hole by its distances from
two edges of the face it is on (so it stays put when the part changes around it)."""
from __future__ import annotations

import numpy as np
from build123d import Cone, Cylinder, Location, Plane, Solid

from . import refs

# size: (clearance hole Ø, ISO 273 medium; counterbore Ø, DIN 974-1; counterbore depth = head height,
# ISO 4762; countersink Ø, ISO 15065, 90°)
ISO = {
    "M2": (2.4, 4.4, 2.0, 4.4),
    "M2.5": (2.9, 5.5, 2.5, 5.5),
    "M3": (3.4, 6.5, 3.0, 6.3),
    "M4": (4.5, 8.0, 4.0, 9.4),
    "M5": (5.5, 10.0, 5.0, 10.4),
    "M6": (6.6, 11.0, 6.0, 12.6),
    "M8": (9.0, 15.0, 8.0, 17.3),
    "M10": (11.0, 18.0, 10.0, 20.0),
    "M12": (13.5, 20.0, 12.0, 24.0),
}
KINDS = {"plain": "Plain", "cbore": "Counterbore", "csink": "Countersink"}


def preset(size: str) -> dict:
    """The default sizes for a screw size: hole, head (counterbore / countersink) Ø and depth."""
    d, cb_d, cb_depth, cs_d = ISO[size]
    return {"d": d, "cb_d": cb_d, "cb_depth": cb_depth, "cs_d": cs_d}


def new_hole(size: str = "M3", kind: str = "plain") -> dict:
    """A hole's settings, as stored on its feature."""
    return {"size": size, "type": kind, "through": True, "depth": 10.0, **preset(size), "from": None}


def describe(h: dict) -> str:
    kind = {"plain": "", "cbore": " counterbored", "csink": " countersunk"}[h["type"]]
    end = "through" if h["through"] else f"{h['depth']:g} mm deep"
    return f"Hole {h['size']}{kind}, {end}"


def check(h: dict) -> None:
    """Raise ValueError if the sizes can't make a hole."""
    if not h["d"] > 0:
        raise ValueError("the hole diameter must be more than zero")
    if not h["through"] and not h["depth"] > 0:
        raise ValueError("the depth must be more than zero")
    if h["type"] == "cbore":
        if not h["cb_d"] > h["d"]:
            raise ValueError("the counterbore must be wider than the hole")
        if not h["cb_depth"] > 0:
            raise ValueError("the counterbore depth must be more than zero")
        if not h["through"] and h["cb_depth"] >= h["depth"]:
            raise ValueError("the counterbore must be shallower than the hole")
    if h["type"] == "csink" and not h["cs_d"] > h["d"]:
        raise ValueError("the countersink must be wider than the hole")


def cutter(h: dict, centre, normal, through_length: float) -> Solid:
    """The solid to cut away: from the face at `centre` into the material (against `normal`)."""
    check(h)
    depth = through_length if h["through"] else h["depth"]
    lift = 0.01 * max(1.0, h["d"])  # start just above the face so the cut opens it cleanly
    plane = Plane(origin=tuple(map(float, centre)), z_dir=tuple(-float(c) for c in normal))
    r = h["d"] / 2
    body = plane * Cylinder(r, depth + lift, align=None).moved(_down(lift))
    if h["type"] == "cbore":
        head = plane * Cylinder(h["cb_d"] / 2, h["cb_depth"] + lift, align=None).moved(_down(lift))
        body = body + head
    elif h["type"] == "csink":
        R = h["cs_d"] / 2
        sink = R - r  # 90°: as deep as it is wide on each side
        cone = plane * Cone(R + lift, r, sink + lift, align=None).moved(_down(lift))
        body = body + cone
    return body.solids()[0] if len(body.solids()) == 1 else body


def _down(d: float) -> Location:
    return Location((0, 0, -d))


# -- placing a hole by two edges
def nearest_edges(face, centre, normal) -> list:
    """The face's nearest straight edge to `centre`, and the nearest one not parallel to it."""
    c = np.asarray(centre, float)
    lines = []
    for e in face.edges():
        d = refs._line_dir(e)
        if d is None:
            continue
        p = refs._vec(e @ 0.5)
        lines.append((_line_distance(c, p, d), e, d))
    lines.sort(key=lambda t: t[0])
    if not lines:
        return []
    first = lines[0]
    second = next((t for t in lines[1:] if abs(float(np.dot(t[2], first[2]))) < 0.99), None)
    return [first[1]] + ([second[1]] if second else [])


def measure(part, centre, normal) -> list[dict] | None:
    """Where a hole at `centre` is, as distances from the nearest edges of the flat face it is on
    (with their signatures, to find them again). None when there's no such face there."""
    if part is None:
        return None
    topo = refs.Topology(part)
    sig = {"kind": "face", "center": list(map(float, centre)), "normal": list(map(float, normal))}
    try:
        face = refs.resolve_face(topo, sig, "the face")
    except refs.RefError:
        return None
    edges = nearest_edges(face, centre, normal)
    return [{"edge": refs.edge_signature(topo, e), "dist": d} for e, d in zip(edges, distances(edges, centre))]


def _line_distance(c, p, d) -> float:
    v = c - p
    return float(np.linalg.norm(v - np.dot(v, d) * d))


def distances(edges, centre) -> list[float]:
    """How far `centre` is from each edge's line (measured in the face)."""
    c = np.asarray(centre, float)
    return [_line_distance(c, refs._vec(e @ 0.5), refs._line_dir(e)) for e in edges]


def place(edges, dists, old_centre, plane_point, normal) -> np.ndarray:
    """The point on the face's plane at dists[k] from edges[k], on the same side of each edge as
    old_centre was. With one edge, old_centre slides to that distance; with none it stays."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    p0 = np.asarray(plane_point, float)
    c = np.asarray(old_centre, float)
    c = c - np.dot(c - p0, n) * n  # onto the face's plane
    rows, rhs = [], []
    for e, dist in zip(edges, dists):
        p, d = refs._vec(e @ 0.5), refs._line_dir(e)
        u = np.cross(n, d)
        u /= np.linalg.norm(u)
        if np.dot(c - p, u) < 0:
            u = -u  # toward the side the hole is on
        rows.append(u)
        rhs.append(float(dist) + float(np.dot(p, u)))
    if len(rows) == 1:
        u = rows[0]
        return c + (rhs[0] - float(np.dot(c, u))) * u
    if len(rows) == 2:
        # c' = c + x u0 + y u1 (in the plane): (c + x u0 + y u1) . u_k = rhs_k
        a = np.array([[rows[0] @ rows[0], rows[1] @ rows[0]], [rows[0] @ rows[1], rows[1] @ rows[1]]])
        b = np.array([rhs[0] - c @ rows[0], rhs[1] - c @ rows[1]])
        x, y = np.linalg.solve(a, b)
        return c + x * rows[0] + y * rows[1]
    return c
