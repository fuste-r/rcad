"""Model edges projected into a sketch: dashed reference geometry, held where the edge falls on the
sketch plane, and found again on every rebuild (by the same edge signature push/pull and fillets
use) so it follows the part when earlier steps change."""
from __future__ import annotations

import math

import numpy as np
from build123d import GeomType

from .refs import RefError, Topology, edge_signature, resolve_edge, topology
from .sketch import Constraint, Sketch

TOL = 1e-6


class ProjectError(ValueError):
    pass


def _uv(plane, p) -> tuple[float, float]:
    return tuple(float(x) for x in plane.to_uv(np.asarray(tuple(p), float))[:2])


def curve_of(sk: Sketch, edge):
    """Where an edge falls on the sketch plane: ("l", a, b), ("c", centre, r) or ("a", centre, start,
    end) with the arc counter-clockwise in the sketch. Raises ProjectError for edges that don't
    project to a line or circle (seen end on, a tilted circle, a spline)."""
    pl = sk.plane
    n = np.asarray(pl.normal, float)
    if edge.geom_type == GeomType.LINE:
        a, b = _uv(pl, edge @ 0), _uv(pl, edge @ 1)
        if math.dist(a, b) < TOL:
            raise ProjectError("the edge points straight at the sketch: it projects to a point")
        return ("l", a, b)
    if edge.geom_type == GeomType.CIRCLE:
        axis = np.asarray(tuple(edge.normal()), float)
        if abs(abs(float(axis @ n)) - 1) > 1e-6:
            raise ProjectError("a round edge tilted to the sketch projects to an ellipse")
        c, r = _uv(pl, edge.arc_center), float(edge.radius)
        if edge.is_closed:
            return ("c", c, r)
        s, e, m = _uv(pl, edge @ 0), _uv(pl, edge @ 1), _uv(pl, edge @ 0.5)
        ang = [math.atan2(q[1] - c[1], q[0] - c[0]) for q in (s, e, m)]
        sweep = (ang[1] - ang[0]) % (2 * math.pi)
        if (ang[2] - ang[0]) % (2 * math.pi) > sweep:
            s, e = e, s  # the edge runs clockwise in the sketch
        return ("a", c, s, e)
    raise ProjectError("only straight and round edges can be projected")


def rings(ends: np.ndarray, normal) -> list[tuple]:
    """The many-sided holes and pins among straight edges `ends` (n × 2 corners × 3): closed loops of six
    sides or more square to `normal`, their corners on one circle. Each (centre, radius)."""
    ends = np.asarray(ends, float).reshape(-1, 2, 3)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    ends = ends[np.abs((ends[:, 1] - ends[:, 0]) @ n) < 1e-5]
    if len(ends) < RING_SIDES:
        return []
    _, at = np.unique(np.round(ends.reshape(-1, 3), 4), axis=0, return_inverse=True)
    at = at.reshape(-1, 2)
    where = np.empty((at.max() + 1, 3))
    where[at.ravel()] = ends.reshape(-1, 3)
    beside: dict = {}
    for a, b in at.tolist():
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    out, seen = [], set()
    for start in beside:
        if start in seen:
            continue
        loop, todo = {start}, [start]
        while todo:
            for q in beside[todo.pop()]:
                if q not in loop:
                    loop.add(q)
                    todo.append(q)
        seen |= loop
        if len(loop) < RING_SIDES or any(len(beside[q]) != 2 for q in loop):
            continue
        p = where[list(loop)]
        mid = p.mean(0)
        x = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
        x /= np.linalg.norm(x)
        q = np.stack([(p - mid) @ x, (p - mid) @ np.cross(n, x)], axis=1)
        c = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0][:2]
        r = np.linalg.norm(q - c, axis=1)
        turn = np.sort(np.arctan2(*(q - c).T[::-1]))
        if np.ptp(r) > 5e-4 * r.max() + 1e-4 or np.diff(turn, append=turn[0] + 2 * math.pi).max() > math.radians(61):
            continue
        out.append((mid + c[0] * x + c[1] * np.cross(n, x), float(r.max())))
    return out


RING_SIDES = 6


def ring_signature(centre, radius: float, normal) -> dict:
    return {"kind": "ring", "center": [float(v) for v in centre], "axis": [float(v) for v in normal], "radius": float(radius)}


def _ring_again(part, sig: dict) -> tuple:
    """(centre, radius) of the many-sided hole `sig` is of, on `part` now (it may have been made round)."""
    n, c0, r0 = np.asarray(sig["axis"], float), np.asarray(sig["center"], float), float(sig["radius"])
    ends, found = [], []
    for e in part.edges():
        if e.geom_type == GeomType.LINE:
            ends.append((tuple(e @ 0), tuple(e @ 1)))
        elif e.geom_type == GeomType.CIRCLE and abs(float(np.asarray(tuple(e.normal())) @ n)) > 1 - 1e-6:
            found.append((np.asarray(tuple(e.arc_center), float), float(e.radius)))
    found += rings(np.array(ends), n) if ends else []
    size = max(float(part.bounding_box().diagonal), 1e-9)
    near = []
    for c, r in found:
        off = c - c0
        across = off - n * float(off @ n)
        if np.linalg.norm(across) <= max(r, r0):  # (not another hole)
            near.append((float(np.linalg.norm(off)) / size + abs(math.log(r / r0)), c, r))
    if not near:
        raise RefError("can't be found after the change")
    return min(near, key=lambda t: t[0])[1:]


def ring_shape(sk: Sketch, centre, radius: float) -> tuple:
    return "c", _uv(sk.plane, centre), float(radius)


def project_ring(sk: Sketch, sig: dict) -> tuple[str, int]:
    """Add the circle through a many-sided hole's corners as projected reference geometry."""
    shape = ring_shape(sk, sig["center"], sig["radius"])
    item = ("c", sk.add_circle(_point(sk, shape[1]), shape[2]))
    sk.construction.add(item)
    sk.projected.append({"sig": sig, "item": list(item)})
    sk.version += 1
    return item


def _again(sk: Sketch, part, topo: Topology, sig: dict, what: str) -> tuple[tuple, dict]:
    """(where the projected edge `sig` is of falls now, its new signature)"""
    if sig.get("kind") == "ring":
        centre, radius = _ring_again(part, sig)
        return ring_shape(sk, centre, radius), ring_signature(centre, radius, sig["axis"])
    edge = resolve_edge(topo, sig, what)
    return curve_of(sk, edge), edge_signature(topo, edge)


def _point(sk: Sketch, uv) -> int:
    """A projected point at uv: one already there among the projected points, or a new held one."""
    for p in sk.projected_points():
        if math.dist(sk.points[p], uv) < TOL * 10:
            return p
    p = sk.add_point(*uv)
    sk.constraints.append(Constraint("fixed", [p]))
    return p


def item_at(sk: Sketch, shape) -> tuple[str, int] | None:
    """The projected item that is already where `shape` (see curve_of) is."""
    return next((tuple(pr["item"]) for pr in sk.projected if _same(sk, pr["item"], shape)), None)


def project(sk: Sketch, part, edge, topo: Topology | None = None) -> tuple[str, int]:
    """Add the edge of `part` to the sketch as projected reference geometry; returns the new item."""
    topo = topo or topology(part)
    sig = edge_signature(topo, edge)
    shape = curve_of(sk, edge)
    if item_at(sk, shape) is not None:
        raise ProjectError("that edge is projected already")
    if shape[0] == "l":
        a, b = _point(sk, shape[1]), _point(sk, shape[2])
        if a == b:
            raise ProjectError("the edge projects to a point")
        item = ("l", sk.add_line(a, b))
    elif shape[0] == "c":
        item = ("c", sk.add_circle(_point(sk, shape[1]), shape[2]))
    else:
        item = ("a", sk.add_arc(*(_point(sk, q) for q in shape[1:])))
    sk.construction.add(item)
    sk.projected.append({"sig": sig, "item": list(item)})
    sk.version += 1
    return item


def _same(sk, item, shape) -> bool:
    k, i = item
    if k != shape[0]:
        return False
    if k == "l":
        ends = {tuple(sk.points[p]) for p in sk.lines[i]}
        return all(any(math.dist(e, q) < TOL * 10 for e in ends) for q in shape[1:])
    if k == "c":
        c, r = sk.circles[i]
        return math.dist(sk.points[c], shape[1]) < TOL * 10 and abs(r - shape[2]) < TOL * 10
    return all(math.dist(sk.points[p], q) < TOL * 10 for p, q in zip(sk.arcs[i], shape[1:]))


def update(sk: Sketch, part) -> bool:
    """Find every projected edge again on `part` and put its geometry where it now falls, then
    solve. Returns whether anything moved. Raises ValueError naming what went wrong."""
    if not sk.projected:
        return False
    if part is None:
        raise ValueError("its projected edges are gone: there is no model before it")
    topo = topology(part)
    moved = False
    for n, pr in enumerate(sk.projected, 1):
        try:
            shape, sig = _again(sk, part, topo, pr["sig"], f"projected edge {n}")
        except (RefError, ProjectError) as e:
            raise ValueError(f"projected edge {n}: {e}") from None
        k, i = pr["item"]
        if k != shape[0]:
            raise ValueError(f"projected edge {n} is no longer a {'line' if k == 'l' else 'circle' if k == 'c' else 'arc'}")
        if k == "l":
            pts, at = sk.lines[i], shape[1:]
        elif k == "c":
            pts, at = (sk.circles[i][0],), shape[1:2]
            if abs(sk.circles[i][1] - shape[2]) > TOL:
                sk.circles[i] = (sk.circles[i][0], shape[2])
                moved = True
        else:
            pts, at = sk.arcs[i], shape[1:]
        for p, uv in zip(pts, at):
            if math.dist(sk.points[p], uv) > TOL:
                sk.points[p] = list(uv)
                moved = True
        pr["sig"] = sig
    if moved and not sk.solve():
        raise ValueError(f"the sketch can't follow its projected edges ({sk.status})")
    return moved
