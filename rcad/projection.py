"""Model edges projected into a sketch: dashed reference geometry, held where the edge falls on the
sketch plane, and found again on every rebuild (by the same edge signature push/pull and fillets
use) so it follows the part when earlier steps change."""
from __future__ import annotations

import math

import numpy as np
from build123d import GeomType

from .refs import RefError, Topology, edge_signature, resolve_edge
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
    topo = topo or Topology(part)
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
    topo = Topology(part)
    moved = False
    for n, pr in enumerate(sk.projected, 1):
        try:
            edge = resolve_edge(topo, pr["sig"], f"projected edge {n}")
            shape = curve_of(sk, edge)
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
        pr["sig"] = edge_signature(topo, edge)
    if moved and not sk.solve():
        raise ValueError(f"the sketch can't follow its projected edges ({sk.status})")
    return moved
