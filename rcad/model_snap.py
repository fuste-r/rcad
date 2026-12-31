"""Snapping to the model while drawing in a sketch: the corners, middles, centres and edges of the part
as they fall on the sketch plane. A click that lands on one brings its edge into the sketch as projected
reference geometry (see projection), and what is drawn is held to that, so it follows the part."""
from __future__ import annotations

import copy
import math

import numpy as np

from . import projection
from .refs import Topology, topology
from .sketch import CONSTRAINT_KINDS, Sketch
from .snapping import Snap, find_snap

MANY_EDGES = 5000  # of a model with more, only the edges on the sketch plane itself
SMOOTH = math.cos(math.radians(35))  # flat faces that meet at less: a mesh's round wall, not an edge to snap to
ON_PLANE = 1e-4  # mm


class ModelEdges:
    """The edges of a part where they fall on a sketch plane: those on the plane first, then the rest."""

    def __init__(self, part, plane, edges=None):
        """edges: [(edge, points along it)] to use, or None for all of the part's."""
        self.part, self.plane = part, plane
        self._topo = None
        self._normals: dict = {}
        if edges is None:
            edges = [(e, [tuple(e @ 0), tuple(e @ 1)] if e.geom_type.name == "LINE" else
                     [tuple(e @ t) for t in (0, 0.25, 0.5, 0.75)]) for e in part.edges()]
        o, n = np.asarray(plane.origin, float), np.asarray(plane.normal, float)
        n = n / np.linalg.norm(n)
        few = len(edges) <= MANY_EDGES
        found = []  # (off the plane, edge, shape)
        for e, pts in edges:
            off = float(np.abs((np.asarray(pts, float) - o) @ n).max()) > ON_PLANE
            if off and (not few or self._smooth(e)):
                continue
            try:
                found.append((off, e, projection.curve_of(_Plane(plane), e), (pts[0], pts[-1])))
            except projection.ProjectError:
                continue
        found.sort(key=lambda f: f[0])
        self.edges = [f[1] for f in found]
        self.shapes = [f[2] for f in found]
        self.off = np.array([f[0] for f in found], bool)
        self.lines = np.array([i for i, s in enumerate(self.shapes) if s[0] == "l"], int)
        self.rounds = np.array([i for i, s in enumerate(self.shapes) if s[0] != "l"], int)
        self.a = np.array([self.shapes[i][1] for i in self.lines], float).reshape(-1, 2)
        self.b = np.array([self.shapes[i][2] for i in self.lines], float).reshape(-1, 2)
        self.c = np.array([self.shapes[i][1] for i in self.rounds], float).reshape(-1, 2)
        self.r = np.array([s[2] if s[0] == "c" else math.dist(s[1], s[2]) for s in (self.shapes[i] for i in self.rounds)],
                          float)
        # what a point can land on: (where, what it is, edge)
        spots = [(q, "point", i) for i, s in enumerate(self.shapes) if s[0] != "c" for q in s[-2:]]
        spots += [(tuple((np.add(s[1], s[2]) / 2).tolist()), "midpoint", i) for i, s in enumerate(self.shapes) if s[0] == "l"]
        spots += [(s[1], "centre", i) for i, s in enumerate(self.shapes) if s[0] != "l"]
        self.rings = {}  # the many-sided holes and pins, numbered on from the edges: their signatures
        lines = [f[3] for f in found if f[2][0] == "l"]
        for centre, r in projection.rings(np.array(lines), n) if lines else ():
            shape = projection.ring_shape(_Plane(plane), centre, r)
            if any(s[0] == "c" and math.dist(s[1], shape[1]) < ON_PLANE for s in self.shapes):
                continue  # (its other end, or a round one there)
            self.rings[len(self.shapes)] = projection.ring_signature(centre, r, n)
            spots.append((shape[1], "centre", len(self.shapes)))
            self.shapes.append(shape)
        self.spots = spots
        self.at = np.array([s[0] for s in spots], float).reshape(-1, 2)

    @property
    def topo(self) -> Topology:
        if self._topo is None:
            self._topo = topology(self.part)
        return self._topo

    def _smooth(self, edge) -> bool:
        """A line between two flat faces that hardly turn there, or where a round face closes on itself."""
        if edge.geom_type.name != "LINE":
            return False
        faces = self.topo.faces_of(edge)
        if len(faces) < 2:
            return True
        a, b = (self._normal(f) for f in faces[:2])
        return a is not None and b is not None and float(a @ b) > SMOOTH

    def _normal(self, face):
        """A flat face's normal, None for a round one (kept: a big face with many holes is slow to ask)."""
        if face not in self._normals:
            self._normals[face] = np.asarray(tuple(face.normal_at()), float) if face.geom_type.name == "PLANE" else None
        return self._normals[face]

    def spot(self, uv, tol: float, middles: bool = True):
        """The corner, or else the middle or centre, nearest uv: (where, what it is, edge number) or None."""
        if not len(self.spots):
            return None
        d = np.hypot(*(self.at - uv).T)
        near = np.flatnonzero(d <= tol)
        near = [k for k in near if middles or self.spots[k][1] != "midpoint"]
        order = {"point": 0, "midpoint": 1, "centre": 1}
        # (of two in the same place, the one on the plane)
        best = min(near, key=lambda k: (order[self.spots[k][1]], round(d[k], 6), self.spots[k][2]), default=None)
        return None if best is None else self.spots[best]

    def near(self, uv, tol: float) -> list[int]:
        """The numbers of the edges that pass within tol of uv, those on the plane first."""
        out = []
        if len(self.lines):
            way = self.b - self.a
            t = np.clip(np.einsum("ij,ij->i", uv - self.a, way) / np.einsum("ij,ij->i", way, way), 0, 1)
            out += self.lines[np.hypot(*(self.a + t[:, None] * way - uv).T) <= tol].tolist()
        if len(self.rounds):
            out += self.rounds[np.abs(np.hypot(*(self.c - uv).T) - self.r) <= tol].tolist()
        out = sorted(out)
        flat = [i for i in out if not self.off[i]]
        return (flat or out)[:20]


class _Plane:
    """(projection.curve_of only looks at a sketch's plane)"""

    def __init__(self, plane):
        self.plane = plane


def snap(sk: Sketch, model: ModelEdges | None, uv, tol: float, smart: bool = True, curves: bool = True, **kw) -> Snap:
    """find_snap, on the model's edges too. The sketch's own points come first, then the model's corners,
    middles and centres, then curves (the sketch's, then the model's), then being level with a point. A
    snap to the model says which edge in `model`: bring it in (see bring_in) before using its numbers."""
    own = find_snap(sk, uv, tol, smart=smart, curves=curves, **kw)
    if not smart or model is None or own.kind in ("point", "midpoint", "touch", "tangent"):
        return own
    spot = model.spot(np.asarray(uv, float), tol, middles=curves)
    if spot is not None:
        return Snap(tuple(map(float, spot[0])), "midpoint" if spot[1] == "midpoint" else "point", model=(spot[2], spot[1]))
    if not curves or own.kind.startswith("on_"):
        return own
    edges = model.near(np.asarray(uv, float), tol)
    if not edges:
        return own
    # the same search with those edges as if they were drawn already
    both = copy.copy(sk)
    both.points, both.lines, both.circles, both.arcs = (list(x) for x in (sk.points, sk.lines, sk.circles, sk.arcs))
    made = {}
    for i in edges:
        k, *at = model.shapes[i]
        pts = [both.add_point(*q) for q in (at[:1] if k == "c" else at)]
        j = both.add_line(*pts) if k == "l" else both.add_circle(pts[0], at[1]) if k == "c" else both.add_arc(*pts)
        made[(k, j)] = i
    got = find_snap(both, uv, tol, curves=True, **{**kw, "skip_points": [*kw.get("skip_points", ()),
                                                                       *range(len(sk.points), len(both.points))]})
    for k, j in (("l", got.line), ("c", got.circle), ("a", got.arc)):
        if j is not None and (k, j) in made:
            got.model = (made[(k, j)], "on")
            return got
    return own


def bring_in(sk: Sketch, model: ModelEdges, s: Snap) -> tuple[Snap, tuple | None]:
    """Project the edge a snap to the model is on into the sketch: (the snap as one to that geometry, the
    new item, or None if it was there already)."""
    i, what = s.model
    shape = model.shapes[i]
    item, new = projection.item_at(sk, shape), None
    if item is None:
        item = new = (projection.project_ring(sk, model.rings[i]) if i in model.rings else
                      projection.project(sk, model.part, model.edges[i], model.topo))
    k, j = item
    out = copy.copy(s)
    out.model = out.line = out.circle = out.arc = None
    if what in ("point", "centre"):
        pts = sk.lines[j] if k == "l" else sk.circles[j][:1] if k == "c" else sk.arcs[j]
        out.point = min(pts, key=lambda p: math.dist(sk.points[p], s.uv))
        out.uv = tuple(sk.points[out.point])
    else:
        setattr(out, {"l": "line", "c": "circle", "a": "arc"}[k], j)
    return out, new


def drop_unused(sk: Sketch, sigs: list) -> bool:
    """Take out those projected edges (named by the signature each was given) that nothing drawn is on or
    held to. Returns whether any went."""
    went = False
    for sig in sigs:
        pr = next((p for p in sk.projected if p["sig"] is sig), None)
        if pr is None or _used(sk, *pr["item"]):
            continue
        k, j = pr["item"]
        pts = set(sk.lines[j]) if k == "l" else {sk.circles[j][0]} if k == "c" else set(sk.arcs[j])
        sk.delete(k, j)
        for p in sorted(pts - _on_points(sk), reverse=True):
            sk.delete("p", p)
        went = True
    if went:
        sk.version += 1
    return went


def _on_points(sk: Sketch, but=()) -> set:
    """The points the sketch's curves and words are on, leaving out items `but`."""
    out = set()
    for k, items in (("l", sk.lines), ("a", sk.arcs), ("s", sk.splines), ("e", sk.ellipses)):
        for i, pts in enumerate(items):
            if (k, i) not in but:
                out |= set(pts)
    out |= {c for i, (c, _) in enumerate(sk.circles) if ("c", i) not in but}
    return out | {t["at"] for t in sk.texts}


def _used(sk: Sketch, k: str, j: int) -> bool:
    pts = set(sk.lines[j]) if k == "l" else {sk.circles[j][0]} if k == "c" else set(sk.arcs[j])
    if pts & _on_points(sk, sk.projected_items()):
        return True
    for c in sk.constraints:
        if c.kind == "fixed":
            continue
        for t, r in zip(CONSTRAINT_KINDS[c.kind][0], c.refs):
            if (t, r) == (k, j) or (t == "p" and r in pts):
                return True
    return False
