"""Stable references to faces and edges across rebuilds.

A feature that works on a face (push/pull) or edges (fillet, chamfer) stores a
*signature* of each: its type, position, size, direction, and the normals of the
faces around it. On rebuild the reference is found again in the new part:

1. an exact match (same place, same type) is taken directly;
2. otherwise every candidate of the same kind is scored by how far it moved and
   how much its size and surroundings changed, and the best one is taken only if
   it is clearly better than the runner-up;
3. a candidate only counts if it is *local*: the old position, projected onto the
   candidate's plane (for an edge: onto each flat face beside it), lands on it.
   That holds when a face grows or moves along its normal (a height or width
   change), and fails for a look-alike face or edge somewhere else. A circle is
   local when its old centre lies inside the new circle, so a hole or boss can
   move, grow or shrink by less than its own radius;
4. if nothing local fits, a face or edge that moved sideways (a boss or pocket
   moved across the part) is found by its likeness: of the same type and
   direction, the same size (a face's area and the lengths of its edges; an
   edge's length, a circle's radius) and the same faces round it. It is taken
   only if it is the one such look-alike in the part (`_look_alike`);
5. if nothing fits, or two candidates fit about equally well, the feature fails
   with a message saying so, instead of silently using a different face or edge.

After a successful match the caller stores the new signature, so references
follow the geometry through a series of edits.
"""
from __future__ import annotations

import math

import numpy as np
from build123d import GeomType, Shape, Vector

from . import shape_cache

EXACT_TOL = 1e-3  # mm: the old position still holds a matching face/edge
MAX_SCORE = 1.5  # beyond this, the best candidate is too different to be the same one
MARGIN = 0.1  # the runner-up must score at least this much worse (plus a share of the best score)
MARGIN_SHARE = 0.25
PRESELECT = 6  # candidates that get the (slower) locality and surroundings checks


class RefError(ValueError):
    """A stored face or edge can't be found again unambiguously."""


def _vec(v) -> np.ndarray:
    return np.array([v.X, v.Y, v.Z], dtype=float)


def _on_plane_face(face, point: np.ndarray, tol: float) -> bool:
    """True if `point`, projected onto the plane of planar `face`, lies on the face."""
    c, n = _vec(face.center()), _vec(face.normal_at())
    p = point - float(np.dot(point - c, n)) * n
    try:
        return float(face.distance_to(Vector(*p))) <= tol
    except Exception:
        return False


class Topology:
    """A part's faces and edges, with edge -> adjacent faces built on demand."""

    def __init__(self, part: Shape):
        self.part = part
        self.faces = part.faces()
        self.edges = part.edges()
        self.vertices = part.vertices()
        self.scale = max(float(part.bounding_box().diagonal), 1e-6)
        self.tol = max(EXACT_TOL, 1e-5 * self.scale)  # "lands on the face" tolerance
        self._edge_faces = None
        self._table = None

    def faces_of(self, edge) -> list:
        if self._edge_faces is None:
            self._edge_faces = {}
            for f in self.faces:
                for fe in shape_cache.edges_of(f):
                    self._edge_faces.setdefault(hash(fe), []).append((fe, f))
        out = []
        for fe, f in self._edge_faces.get(hash(edge), []):
            if fe.wrapped.IsSame(edge.wrapped) and not any(f.wrapped.IsSame(g.wrapped) for g in out):
                out.append(f)
        return out


    def edge_table(self) -> tuple:
        """Every edge's (type name, middle, direction: NaN for one that isn't straight, length), as arrays."""
        if self._table is None:
            facts = [shape_cache.edge_facts(e) for e in self.edges]
            dirs = np.full((len(facts), 3), np.nan)
            for k, (name, _mid, pts, _length) in enumerate(facts):
                if name == "LINE":
                    d = pts[1] - pts[0]
                    n = float(np.linalg.norm(d))
                    if n > 1e-12:
                        dirs[k] = d / n
            self._table = (np.array([f[0] for f in facts], object), np.array([f[1] for f in facts], float).reshape(-1, 3),
                           dirs, np.array([f[3] for f in facts], float))
        return self._table

    def faces_at(self, vertex) -> list:
        """The faces meeting at a vertex."""
        return [f for f in self.faces if any(v.wrapped.IsSame(vertex.wrapped) for v in f.vertices())]


_RECENT: list[Topology] = []


def topology(part: Shape) -> Topology:
    """The Topology of a part, kept for the last few: steps in a row look for things on the same one."""
    for t in _RECENT:
        if t.part is part:
            return t
    t = Topology(part)
    _RECENT.insert(0, t)
    del _RECENT[4:]
    return t


# -- signatures
def _normal_at(face, point) -> list[float]:
    try:
        n = _vec(face.normal_at(point)) if face.geom_type != GeomType.PLANE else _vec(face.normal_at())
    except Exception:
        return [0.0, 0.0, 0.0]
    return n.tolist()


def _line_dir(edge) -> np.ndarray | None:
    if edge.geom_type != GeomType.LINE:
        return None
    d = _vec(edge @ 1) - _vec(edge @ 0)
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-12 else None


def face_signature(topo: Topology, face, twins: bool = True) -> dict:
    nbr = []
    for e in face.edges():
        mid = e @ 0.5
        for g in topo.faces_of(e):
            if not g.wrapped.IsSame(face.wrapped):
                nbr.append(_normal_at(g, mid))
    return {"kind": "face", "type": face.geom_type.name, "center": _vec(face.center()).tolist(),
            "normal": _vec(face.normal_at()).tolist(), "area": float(face.area), "nbr": nbr,
            "perim": _perimeter(face)} | ({"twins": _face_twins(topo, face, nbr)} if twins else {})


def _face_twins(topo: Topology, face, nbr) -> list:
    """Where the faces are that already look just like this one (see _look_alike)."""
    if face.geom_type != GeomType.PLANE:
        return []
    n0 = _vec(face.normal_at())
    sig = {"area": float(face.area), "perim": _perimeter(face), "nbr": nbr}
    return [_vec(f.center()).tolist() for f in topo.faces
            if f.geom_type == GeomType.PLANE and not f.wrapped.IsSame(face.wrapped)
            and float(np.dot(_vec(f.normal_at()), n0)) > 0.999 and _face_alike(topo, sig, f)]


def _perimeter(face) -> list[float]:
    """A face's edge lengths, longest first: its outline's shape, wherever it is."""
    return sorted((round(float(e.length), 6) for e in face.edges()), reverse=True)


LIKE_SIZE = 0.01  # a look-alike's sizes (area, lengths, radius) are the same within this share


def _same_size(a, b) -> bool:
    if a is None or b is None:
        return True
    return abs(float(a) - float(b)) <= LIKE_SIZE * max(abs(float(a)), abs(float(b))) + 1e-6


def _look_alike(found: list, what: str, error: RefError):
    """The one look-alike of a face or edge that moved sideways, else the error it failed with (or one
    saying how many look alike)."""
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise RefError(f"{what} moved, and {len(found)} in the part now look just like it (pick it again)")
    raise error


def edge_signature(topo: Topology, edge, quick: bool = False) -> dict:
    """`quick`: without what tells it from its look-alikes, which takes a while on a part of thousands of faces."""
    mid = edge @ 0.5
    d = _line_dir(edge)
    sig = {"kind": "edge", "type": edge.geom_type.name, "mid": _vec(mid).tolist(),
           "dir": None if d is None else d.tolist(), "length": float(edge.length), "radius": None,
           "faces": [_normal_at(f, mid) for f in topo.faces_of(edge)]}
    circle = _circle(edge)
    if circle is not None:
        sig["center"], sig["axis"], sig["radius"] = circle[0].tolist(), circle[1].tolist(), circle[2]
    if quick:
        return sig
    convex = _convex(topo, edge)
    if convex is not None:
        sig["convex"] = convex
    sig["twins"] = _edge_twins(topo, edge, sig)
    return sig


def _edge_where(e, circle) -> np.ndarray:
    """Where an edge is, for telling look-alikes apart: a circle's centre, else its middle."""
    return circle[0] if circle is not None else _vec(e @ 0.5)


def _edge_twins(topo: Topology, edge, sig) -> list:
    """Where the edges are that already look just like this one (see _look_alike)."""
    d0 = _line_dir(edge)
    out = []
    types, _mids, dirs, lengths = topo.edge_table()
    mine = float(edge.length)
    near = (types == edge.geom_type.name) & (np.abs(lengths - mine) <= LIKE_SIZE * np.maximum(np.abs(lengths), abs(mine)) + 1e-6)
    if d0 is not None:
        near &= np.abs(dirs @ d0) >= 0.999  # (never so for NaN)
    for k in np.flatnonzero(near):
        e = topo.edges[k]
        if e.wrapped.IsSame(edge.wrapped):
            continue
        circle = _circle(e) if sig.get("radius") is not None else None
        if _edge_alike(topo, sig, e, circle):
            out.append(_edge_where(e, circle).tolist())
    return out


def _convex(topo: Topology, edge) -> bool | None:
    """Is the edge an outside corner (True) or an inside one (False)? None if it can't be told (not two
    faces, or they meet flat)."""
    faces = topo.faces_of(edge)
    if len(faces) != 2:
        return None
    mid = edge @ 0.5
    n1, n2 = (np.asarray(_normal_at(f, mid), float) for f in faces)
    if float(np.linalg.norm(n1 - n2)) < 1e-3:
        return None
    step = n1 - n2
    probe = _vec(mid) + step / float(np.linalg.norm(step)) * max(topo.tol * 10, 1e-3)
    try:
        return not topo.part.is_inside(tuple(map(float, probe)))
    except Exception:
        return None


def vertex_signature(topo: Topology, vertex) -> dict:
    """A corner: where it is and the normals of the faces meeting there (which corner of the solid)."""
    p = _vec(vertex)
    return {"kind": "vertex", "at": p.tolist(), "faces": [_normal_at(f, Vector(*p)) for f in topo.faces_at(vertex)]}


def resolve_vertex(topo: Topology, sig: dict, what: str = "its point"):
    """The vertex in `topo` that `sig` refers to (the same kind of corner, nearest); raises RefError."""
    p0 = np.asarray(sig["at"], float)
    for v in topo.vertices:
        if float(np.linalg.norm(_vec(v) - p0)) < EXACT_TOL:
            return v
    scored = []
    for v in sorted(topo.vertices, key=lambda v: float(np.linalg.norm(_vec(v) - p0)))[:PRESELECT * 2]:
        miss = _normals_mismatch(sig.get("faces") or [], [_normal_at(f, Vector(*_vec(v))) for f in topo.faces_at(v)])
        if miss > 0.25:
            continue  # another kind of corner (e.g. the bottom one under a top corner)
        scored.append((float(np.linalg.norm(_vec(v) - p0)) / topo.scale + miss, v))
    return _pick(scored, what)


def _circle(edge):
    """(centre, unit axis, radius) of a circular edge (full circle or arc), else None."""
    if edge.geom_type != GeomType.CIRCLE:
        return None
    try:
        ax = edge.arc_center, edge.normal(), float(edge.radius)
    except Exception:
        return None
    a = _vec(ax[1])
    return _vec(ax[0]), a / max(float(np.linalg.norm(a)), 1e-12), ax[2]


def edge_path(edge) -> list[tuple]:
    """Sampled points along an edge (2 for a line, 32 otherwise), like the mesh polylines."""
    n = 2 if edge.geom_type == GeomType.LINE else 32
    return [tuple(map(float, _vec(edge @ (i / (n - 1))))) for i in range(n)]


# -- scoring
def _ratio(a, b) -> float:
    if a is None or b is None:
        return 0.0
    return min(abs(math.log(max(a, 1e-9) / max(b, 1e-9))), 3.0)


def _normals_mismatch(ns0, ns1) -> float:
    """Share of normals in one list with no (nearly) equal normal in the other."""
    if not ns0 and not ns1:
        return 0.0
    a, b = np.asarray(ns0, float).reshape(-1, 3), np.asarray(ns1, float).reshape(-1, 3)
    matched = sum(1 for n in a if len(b) and float(np.max(b @ n)) > 0.999)
    return 1.0 - matched / max(len(a), len(b))


def _pick(scored: list[tuple[float, object]], what: str):
    """The clearly-best candidate, or a RefError saying why there isn't one."""
    if not scored:
        raise RefError(f"{what} can't be found after the change")
    scored.sort(key=lambda t: t[0])
    best = scored[0][0]
    if best > MAX_SCORE:
        raise RefError(f"{what} changed too much to be found again")
    if len(scored) > 1 and scored[1][0] - best < MARGIN + MARGIN_SHARE * best:
        close = sum(1 for s, _ in scored if s - best < MARGIN + MARGIN_SHARE * best)
        raise RefError(f"{what} is ambiguous after the change ({close} similar candidates)")
    return scored[0][1]


def resolve_face(topo: Topology, sig: dict, what: str = "its face"):
    """The planar face in `topo` that `sig` refers to; raises RefError."""
    c0, n0 = np.asarray(sig["center"], float), np.asarray(sig["normal"], float)
    n0 = n0 / max(float(np.linalg.norm(n0)), 1e-12)
    planes = [(f, _vec(f.center()), _vec(f.normal_at())) for f in topo.faces if f.geom_type == GeomType.PLANE]
    same_dir = [(f, c) for f, c, n in planes if float(np.dot(n, n0)) > 0.999]
    for f, c in same_dir:  # exact: still there
        if float(np.linalg.norm(c - c0)) < EXACT_TOL:
            return f
    area0 = sig.get("area")
    cheap = sorted(((float(np.linalg.norm(c - c0)) / topo.scale + 0.5 * _ratio(f.area, area0), f)
                    for f, c in same_dir), key=lambda t: t[0])[:PRESELECT]
    scored = []
    for s, f in cheap:
        if not _on_plane_face(f, c0, topo.tol):
            continue  # a look-alike elsewhere, not this face moved or resized
        if "nbr" in sig:
            s += 0.5 * _normals_mismatch(sig["nbr"], face_signature(topo, f, twins=False)["nbr"])
        scored.append((s, f))
    try:
        return _pick(scored, what)
    except RefError as e:
        if "ambiguous" in str(e):
            raise
        if "twins" not in sig:
            raise  # (an older signature: it doesn't know where its look-alikes were)
        found = [f for f, c in same_dir if not _was_twin(c, sig["twins"], topo) and _face_alike(topo, sig, f)]
        return _look_alike(found, what, e)


def _face_alike(topo: Topology, sig: dict, f) -> bool:
    """Is f the same face as `sig`, moved (the same area, outline and faces round it)?"""
    if not _same_size(f.area, sig.get("area")):
        return False
    if "perim" in sig:
        mine = _perimeter(f)
        if len(mine) != len(sig["perim"]) or not all(_same_size(a, b) for a, b in zip(mine, sig["perim"])):
            return False
    return "nbr" not in sig or _normals_mismatch(sig["nbr"], face_signature(topo, f, twins=False)["nbr"]) == 0.0


def resolve_any_face(topo: Topology, sig: dict, what: str = "its face"):
    """The face in `topo` that `sig` refers to, flat or curved; raises RefError. Flat faces are found
    as in resolve_face; a curved one is the nearest of its type whose size is about the same."""
    if sig.get("type", "PLANE") == "PLANE":
        return resolve_face(topo, sig, what)
    c0 = np.asarray(sig["center"], float)
    same = [f for f in topo.faces if f.geom_type.name == sig["type"]]
    for f in same:
        if float(np.linalg.norm(_vec(f.center()) - c0)) < EXACT_TOL:
            return f
    scored = [(float(np.linalg.norm(_vec(f.center()) - c0)) / topo.scale + 0.5 * _ratio(f.area, sig.get("area")), f)
              for f in same]
    return _pick(scored, what)


def resolve_edge(topo: Topology, sig: dict, what: str = "its edge"):
    """The edge in `topo` that `sig` refers to; raises RefError."""
    m0 = np.asarray(sig["mid"], float)
    etype = sig.get("type")
    d0 = None if sig.get("dir") is None else np.asarray(sig["dir"], float)
    # a circle is placed by its centre: the midpoint sits wherever the seam puts it on the rim
    c0 = None if sig.get("center") is None else np.asarray(sig["center"], float)
    a0 = None if sig.get("axis") is None else np.asarray(sig["axis"], float)
    types, mids, dirs, lengths = topo.edge_table()
    fits = np.ones(len(types), bool) if etype is None else types == etype
    away = np.linalg.norm(mids - m0, axis=1)
    there = np.flatnonzero(fits & (away < EXACT_TOL))
    if len(there):
        return topo.edges[there[0]]  # exact: still there
    if d0 is not None:
        fits = fits & (np.abs(dirs @ d0) >= 0.999)  # a straight edge keeps its direction
    cands = []
    for k in np.flatnonzero(fits):
        e = topo.edges[k]
        circle = _circle(e) if c0 is not None else None
        if circle is not None:
            if a0 is not None and abs(float(np.dot(circle[1], a0))) < 0.999:
                continue  # a circle keeps its axis direction
            moved = float(np.linalg.norm(circle[0] - c0))
        else:
            moved = float(away[k])
        s = moved / topo.scale + 0.5 * _ratio(float(lengths[k]), sig.get("length"))
        if circle is not None:
            s += 0.5 * _ratio(circle[2], sig.get("radius"))
        cands.append((s, e, circle))
    cands.sort(key=lambda t: t[0])
    scored = []
    for s, e, circle in cands[:PRESELECT]:
        if circle is not None and abs(float(np.dot(circle[1], a0 if a0 is not None else circle[1]))) < 0.999:
            continue
        faces = topo.faces_of(e)
        if circle is not None:
            # local: the old centre, slid along the axis onto the new circle's plane, is inside it
            off = c0 - circle[0]
            off -= float(np.dot(off, circle[1])) * circle[1]
            if float(np.linalg.norm(off)) > max(circle[2], float(sig.get("radius") or 0.0)) + topo.tol:
                continue  # a look-alike hole or rim elsewhere
        elif not all(_on_plane_face(f, m0, topo.tol) for f in faces if f.geom_type == GeomType.PLANE):
            continue  # a look-alike elsewhere, not this edge moved or resized
        if sig.get("faces"):
            mid = e @ 0.5
            s += 0.5 * _normals_mismatch(sig["faces"], [_normal_at(f, mid) for f in faces])
        scored.append((s, e))
    try:
        return _pick(scored, what)
    except RefError as err:
        if "ambiguous" in str(err):
            raise
        if "twins" not in sig:
            raise
        found = [e for _s, e, circle in cands
                 if not _was_twin(_edge_where(e, circle), sig["twins"], topo) and _edge_alike(topo, sig, e, circle)]
        return _look_alike(found, what, err)


def _was_twin(at, twins: list, topo: Topology) -> bool:
    """Is `at` where one of its look-alikes already was (another face or edge, not this one moved)?"""
    return any(float(np.linalg.norm(np.asarray(at, float) - np.asarray(t, float))) < topo.tol for t in twins)


def _edge_alike(topo: Topology, sig: dict, e, circle) -> bool:
    """Is e the same edge as `sig`, moved (the same length or radius, the same faces either side)?"""
    if not _same_size(e.length, sig.get("length")):
        return False
    if circle is not None and not _same_size(circle[2], sig.get("radius")):
        return False
    if not sig.get("faces"):
        return False  # (an old signature without them: too little to know it by)
    mid = e @ 0.5
    if _normals_mismatch(sig["faces"], [_normal_at(f, mid) for f in topo.faces_of(e)]) != 0.0:
        return False
    return "convex" not in sig or _convex(topo, e) == sig["convex"]  # (not an inside corner where it was an outside one)


# -- bodies
def body_signature(solid) -> dict:
    bb = solid.bounding_box()
    return {"kind": "body", "center": _vec(solid.center()).tolist(), "volume": float(solid.volume),
            "min": _vec(bb.min).tolist(), "max": _vec(bb.max).tolist()}


def resolve_body(solids: list, sig: dict, scale: float, what: str = "its body") -> int:
    """Index in `solids` of the body `sig` refers to; raises RefError.

    Exact when a body still has the same centre and volume. Otherwise a body counts only
    if the old centre lies inside its bounding box (it grew, shrank or moved a little),
    and the nearest one by centre and volume is taken if it is clearly the best."""
    c0 = np.asarray(sig["center"], float)
    tol = max(EXACT_TOL, 1e-5 * scale)
    scored = []
    for i, s in enumerate(solids):
        c = _vec(s.center())
        if float(np.linalg.norm(c - c0)) < EXACT_TOL and _ratio(float(s.volume), sig.get("volume")) < 1e-6:
            return i
        bb = s.bounding_box()
        lo, hi = _vec(bb.min) - tol, _vec(bb.max) + tol
        if not (np.all(c0 >= lo) and np.all(c0 <= hi)):
            continue  # another body, not this one changed
        scored.append((float(np.linalg.norm(c - c0)) / max(scale, 1e-6)
                       + 0.5 * _ratio(float(s.volume), sig.get("volume")), i))
    return _pick(scored, what)
