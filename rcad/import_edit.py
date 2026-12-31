"""What can be changed about an imported part, as settings of its import step: its scale, a mesh made
simpler, a mesh's many-sided holes and pins made truly round, and small holes and rounds taken away.
The part as it was read stays in the project, so each setting can be changed or put back later.

`imported["edit"]` holds the settings that aren't at their default (see DEFAULTS)."""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = {"scale": 1.0,
            "simplify": 0.0,  # mesh: mm its flat areas may be off by; 0: as it is
            "round": False,  # mesh: many-sided holes and pins become cylinders
            "holes": 0.0,  # round holes up to this diameter are filled
            "rounds": 0.0}  # rounded edges up to this radius are made sharp
MESHES = ("stl", "3mf")
MIN_SIDES = 12  # fewer sides than this (a hexagon socket) are meant to be flat


def is_mesh(imported: dict) -> bool:
    return imported.get("format") in MESHES


def settings(imported: dict) -> dict:
    """All the settings, from a project file's (anything missing or odd at its default)."""
    out = dict(DEFAULTS)
    given = imported.get("edit")
    for k, v in (given.items() if isinstance(given, dict) else ()):
        if k == "round":
            out[k] = bool(v)
        elif k in out and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
            out[k] = float(v)
    if not out["scale"] > 0:
        out["scale"] = 1.0
    if not is_mesh(imported):
        out["simplify"], out["round"] = 0.0, False
    return out


def changed(imported: dict) -> dict:
    """The settings that aren't at their default."""
    return {k: v for k, v in settings(imported).items() if v != DEFAULTS[k]}


def describe(imported: dict, unit) -> str:
    e = changed(imported)
    said = []
    if "scale" in e:
        said.append(f"× {e['scale']:g}")
    if "simplify" in e:
        said.append(f"simplified within {unit.fmt(e['simplify'])}")
    if "round" in e:
        said.append("holes made round")
    if "holes" in e:
        said.append(f"no holes to Ø {unit.fmt(e['holes'])}")
    if "rounds" in e:
        said.append(f"no rounds to R {unit.fmt(e['rounds'])}")
    return ", ".join(said)


def apply(shape, e: dict):
    """The part `shape` with settings `e` made to it. Sizes are of the scaled part."""
    from build123d import Compound
    if e["scale"] != 1.0:
        shape = _scaled(shape, e["scale"])
    out = []
    for solid in shape.solids():
        for part in _made_round(solid, e["simplify"]) if e["round"] else _simplified(solid, e["simplify"]):
            if e["holes"]:
                part = _without(part, small_holes(part, e["holes"]))
            if e["rounds"]:
                part = _without(part, small_rounds(part, e["rounds"]), room=e["rounds"])
            out.append(part)
    if not out:
        raise ValueError("nothing is left of the imported part")
    return out[0] if len(out) == 1 else Compound(out)


def _scaled(shape, k: float):
    from build123d import Shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf
    t = gp_Trsf()
    t.SetScale(gp_Pnt(0, 0, 0), k)
    return Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, t, True).Shape())


def _simplified(solid, tol: float) -> list:
    """The solid with fewer flat faces."""
    from . import mesh
    if not tol:
        return [solid]
    pts, tris = mesh.from_solid(solid)
    p, t, _ = mesh.simplify(pts, tris, tol)
    got = mesh.solids(p, t) if len(t) < len(tris) else []
    if not got or not all(_good(s) for s in got):
        return [solid]  # (nothing to gain, or no good: as it was)
    return got


def _good(solid) -> bool:
    """A solid that is sound and can be shown (now and then OpenCascade calls one valid that can't)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopLoc import TopLoc_Location
    if not solid.is_valid:
        return False
    BRepMesh_IncrementalMesh(solid.wrapped, max(1e-3 * solid.bounding_box().diagonal, 1e-3), False, 0.5, True)
    ok = all(BRep_Tool.Triangulation_s(f.wrapped, TopLoc_Location()) is not None for f in solid.faces())
    BRepTools.Clean_s(solid.wrapped)
    return ok


# -- faces and what is beside them
class _Faces:
    """A solid's faces, by number, with the faces across each edge."""

    def __init__(self, solid):
        self.faces = list(solid.faces())
        self.beside = [set() for _ in self.faces]
        self.across: dict = {}  # edge -> the faces it is on (build123d's edges: the same one either way round)
        for i, f in enumerate(self.faces):
            for edge in f.edges():
                self.across.setdefault(edge, set()).add(i)
        for on in self.across.values():
            for i in on:
                self.beside[i] |= on - {i}

    def smooth(self, edge, i: int, j: int) -> bool:
        """Faces i and j run into each other without a corner at the edge."""
        p = edge @ 0.5
        a, b = (np.asarray(tuple(self.faces[k].normal_at(p)), float) for k in (i, j))
        return float(a @ b) > math.cos(math.radians(1.0))


def _round(face):
    """A cylinder, cone, sphere or torus face: (kind, radius (a torus: of its tube; a cone: the
    largest), degrees round its axis, whether it is hollow, axis point, axis direction); None for others."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    kind = face.geom_type.name
    if kind not in ("CYLINDER", "CONE", "SPHERE", "TORUS"):
        return None
    s = BRepAdaptor_Surface(face.wrapped)
    of = {"CYLINDER": s.Cylinder, "CONE": s.Cone, "SPHERE": s.Sphere, "TORUS": s.Torus}[kind]()
    if kind == "SPHERE":
        ax = of.Position().Axis()
    else:
        ax = of.Axis()
    c, d = np.asarray(ax.Location().Coord()), np.asarray(ax.Direction().Coord())
    u0, u1 = s.FirstUParameter(), s.LastUParameter()
    v0, v1 = s.FirstVParameter(), s.LastVParameter()
    p = np.asarray(tuple(face.position_at(0.5, 0.5)), float)
    n = np.asarray(tuple(face.normal_at(face.position_at(0.5, 0.5))), float)
    out = (p - c) - d * float((p - c) @ d)
    if kind == "CONE":
        r = max(abs(of.RefRadius() + v * math.sin(of.SemiAngle())) for v in (v0, v1))
    else:
        r = of.MinorRadius() if kind == "TORUS" else of.Radius()
    return kind, float(r), math.degrees(u1 - u0), float(n @ out) < 0, c, d


def small_holes(solid, d: float) -> list[set]:
    """The round holes no wider than `d`, each as the faces to take away: its wall, its bottom, and a
    head or a cone that is no wider either."""
    t = _Faces(solid)
    info = [_round(f) for f in t.faces]
    lines: dict = {}  # walls round the same axis (one may be written as two halves)
    for i, r in enumerate(info):
        if r is None or r[0] not in ("CYLINDER", "CONE") or not r[3] or 2 * r[1] > d * (1 + 1e-6):
            continue
        _, _, _, _, c, way = r
        way = way * (1 if way[np.argmax(np.abs(way))] > 0 else -1)
        at = c - way * float(c @ way)
        lines.setdefault(tuple(np.round(np.concatenate([way, at]), 4) + 0.0), []).append(i)
    out = []
    for walls in lines.values():
        some = set()
        for g in _touching(t, walls):
            turns: dict = {}
            for i in g:
                key = info[i][0], round(info[i][1], 4)
                turns[key] = turns.get(key, 0) + info[i][2]
            # all the way round, not a slot's end or a rounded corner
            if all(turn > 359.9 for turn in turns.values()) and any(kind == "CYLINDER" for kind, _ in turns):
                some |= g
        for g in _touching(t, _enclosed(t, some)):
            # a countersink too wide to go: without its hole it would run on to a point
            if not any(info[j] is not None and info[j][0] == "CONE" and info[j][3] for i in g for j in t.beside[i] - g):
                out.append({t.faces[i] for i in g})
    return out


def small_rounds(solid, r: float) -> list[set]:
    """The rounded edges and corners of radius up to `r`, each run of them as the faces to take away."""
    t = _Faces(solid)
    pick = []
    for i, f in enumerate(t.faces):
        q = _round(f)
        if q is None or q[0] == "CONE" or q[1] > r * (1 + 1e-6) or (q[0] == "CYLINDER" and q[2] > 181):
            continue
        pick.append(i)
    own = {i: [] for i in pick}
    for edge, on in t.across.items():
        if len(on) == 2:
            for i in on:
                if i in own:
                    own[i].append((edge, *(on - {i})))
    smooth = {i for i in pick if sum(t.smooth(e, i, j) for e, j in own[i]) >= 2}
    return [{t.faces[i] for i in g} for g in _touching(t, smooth)]


def _enclosed(t: _Faces, some: set) -> set:
    """Faces `some` and those with nothing but them beside them: a hole's bottom, step or drill point, a
    pin's top."""
    some = set(some)
    while True:
        more = {j for i in some for j in t.beside[i] if j not in some and t.beside[j] <= some}
        if not more:
            return some
        some |= more


def _touching(t: _Faces, some) -> list[set]:
    """Faces `some` in groups that touch."""
    left, out = set(some), []
    while left:
        g, todo = set(), [left.pop()]
        while todo:
            i = todo.pop()
            g.add(i)
            near = t.beside[i] & left
            left -= near
            todo += near
        out.append(g)
    return out


def _without(solid, groups: list[set], room: float = 0.0):
    """The solid with each group of faces taken away and the faces round them extended to close up. A
    group whose neighbours don't meet stays."""
    if not groups:
        return solid
    got = _defeatured(solid, set().union(*groups), room)
    if got is not None:
        return got
    if len(groups) == 1:
        return solid
    half = len(groups) // 2  # one of them can't go: find the ones that can
    solid = _without(solid, groups[:half], room)
    there = set(solid.faces())
    rest = [g for g in groups[half:] if all(f in there for f in g)]
    return _without(solid, rest, room)


def _unwalled(solid, faces):
    """The solid without `faces` where they only leave whole inner outlines (holes) in the faces round
    them, which then go too: a hole's wall and bottom, a pin's wall and top. Exact, and quick however many
    faces there are. None when they are more mixed up with the rest."""
    from build123d import Edge, Solid
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Iterator, TopoDS_Shell
    faces = set(faces)
    rim = {e for f in faces for e in f.edges()}
    build, shells = BRep_Builder(), []
    for old in solid.shells():
        shell, n = TopoDS_Shell(), 0
        build.MakeShell(shell)
        for f in old.faces():
            if f in faces:
                continue
            face = f.wrapped
            if any(e in rim for e in f.edges()):
                flat = face.Oriented(TopAbs_FORWARD)
                outer = BRepTools.OuterWire_s(TopoDS.Face(flat))
                new = flat.EmptyCopied()
                wires = TopoDS_Iterator(flat)
                while wires.More():
                    w = wires.Value()
                    wires.Next()
                    ex, on = TopExp_Explorer(w, TopAbs_EDGE), []
                    while ex.More():
                        on.append(Edge(TopoDS.Edge(ex.Current())) in rim)
                        ex.Next()
                    if any(on) and (not all(on) or w.IsSame(outer)):
                        return None
                    if not any(on):
                        build.Add(new, w)
                face = new.Oriented(face.Orientation())
            build.Add(shell, face)
            n += 1
        if n:
            shell.Closed(True)
            shells.append(shell)
    if not shells:
        return None
    make = BRepBuilderAPI_MakeSolid(shells[0])
    for shell in shells[1:]:
        make.Add(shell)
    out = Solid(make.Solid())
    return out if _good(out) else None


def _defeatured(solid, faces, room: float):
    from build123d import Shape
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    quick = _unwalled(solid, faces)
    if quick is not None:
        return quick
    try:
        d = BRepAlgoAPI_Defeaturing()
        d.SetShape(solid.wrapped)
        for f in faces:
            d.AddFaceToRemove(f.wrapped)
        d.SetRunParallel(True)
        d.Build()
        got = [q for q in Shape.cast(d.Shape()).solids() if q.volume > 1e-9] if d.IsDone() else []
    except Exception:
        return None
    if len(got) != 1 or not _good(got[0]):
        return None
    left = set(got[0].faces())
    if any(f in left for f in faces):
        return None
    was, now = solid.bounding_box(), got[0].bounding_box()
    slack = room + 1e-4 * was.diagonal  # (faces that only meet far away)
    if any(a < b - slack for a, b in zip(tuple(now.min), tuple(was.min))) or \
            any(a > b + slack for a, b in zip(tuple(now.max), tuple(was.max))):
        return None
    return got[0]


# -- many-sided walls made round
def round_walls(solid, t=None) -> list[dict]:
    """The many-sided holes and pins of a flat-faced solid that stand for round ones. Each starts at a rim
    on a flat face, its corners on a circle, and goes on through rings of facets whose corners lie on one
    cylinder or cone round that axis (a wall, a chamfer, a countersink, a drill's point), to a flat face, square
    or sloping, or a point. Each {"at": the middle of its first rim, "way": from there along the axis,
    "r": its largest radius, "h", "hole": hollow, "open": whether the face at its (first, last) end looks out
    of it, "line": its outline [(distance along the axis, radius)], "slope": the (point, normal) of the
    last end's face if that slopes, else None, "faces": the numbers of the faces that make it}."""
    t = t or _Faces(solid)
    m = _Facets(t)
    out, seen = [], set()
    for i, f in enumerate(t.faces):
        if not m.flat[i] or len(m.edges[i]) < MIN_SIDES:
            continue
        for wire in f.wires():
            rim = wire.edges()
            if len(rim) < MIN_SIDES or any(e not in m.ends for e in rim):
                continue
            rod = _rod(m, i, rim)
            if rod is not None and rod["faces"] not in seen:  # (it is found from its other end too)
                seen.add(rod["faces"])
                out.append(rod)
    return out


class _Facets:
    """The flat faces of a solid: their normals, straight edges and corners."""

    def __init__(self, t: _Faces):
        from OCP.BRep import BRep_Tool
        from OCP.TopExp import TopExp
        self.across = t.across
        self._corners: dict = {}
        self.ends = {}  # straight edge -> its two corners
        for e in t.across:
            if e.geom_type.name == "LINE":
                self.ends[e] = tuple(np.asarray(BRep_Tool.Pnt_s(v).Coord()) for v in
                                     (TopExp.FirstVertex_s(e.wrapped), TopExp.LastVertex_s(e.wrapped)))
        self.normal = np.zeros((len(t.faces), 3))
        self.flat = np.zeros(len(t.faces), bool)
        self.edges = [list(f.edges()) for f in t.faces]
        for i, f in enumerate(t.faces):
            if f.geom_type.name == "PLANE":
                self.flat[i], self.normal[i] = True, tuple(f.normal_at())

    def beyond(self, i: int, edge) -> int | None:
        others = self.across.get(edge, set()) - {i}
        return next(iter(others)) if len(others) == 1 else None

    def corners(self, i: int):
        """A face's corners (None if one of its edges is curved)."""
        if i not in self._corners:  # (kept: a big face with many holes is asked for at each of them)
            curved = any(e not in self.ends for e in self.edges[i])
            self._corners[i] = None if curved else np.array([p for e in self.edges[i] for p in self.ends[e]])
        return self._corners[i]


def _rod(m: _Facets, base: int, rim) -> dict | None:
    """The rod that starts at a rim of flat face `base`."""
    n = m.normal[base]
    pts = np.array([p for e in rim for p in m.ends[e]])
    x = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    p = np.stack([pts @ x, pts @ y], axis=1)
    near = p.mean(0)
    q = p - near
    sol = np.linalg.lstsq(np.concatenate([2 * q, np.ones((len(q), 1))], axis=1), (q ** 2).sum(1), rcond=None)[0]
    c = sol[:2] + near
    dist = np.linalg.norm(p - c, axis=1)
    r = float(dist.max())
    slack = 5e-4 * r + 1e-4  # (files keep about six figures)
    if np.ptp(dist) > slack:
        return None
    turn = np.sort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))
    if np.diff(turn, append=turn[0] + 2 * math.pi).max() > 2 * math.pi / MIN_SIDES + 1e-2:
        return None
    centre = c[0] * x + c[1] * y + n * float((pts @ n).mean())
    rows = [(e, m.beyond(base, e)) for e in rim]
    if any(j is None or not m.flat[j] for _, j in rows):
        return None
    beside = m.corners(rows[0][1])
    if beside is None:
        return None
    z = (beside - centre) @ n
    way = n * (1.0 if z[np.argmax(np.abs(z))] > 0 else -1.0)
    line, faces, leans, hole = [(0.0, r)], set(), [], None
    while True:
        band = _band(m, rows, centre, way, line[-1], slack, hole)
        if band is None or band["faces"] & faces:
            return None
        faces |= band["faces"]
        hole = band["hole"]
        lean = math.atan(band["lean"])
        if leans and abs(lean - leans[-1]) < math.radians(20):
            return None  # (bending little by little: a rounded edge, a ball)
        leans.append(lean)
        end = slope = None
        if not band["rim"]:  # it comes to a point
            if band["last"][1] > slack:
                return None
            line.append((band["last"][0], 0.0))
            end = False
        else:
            corners = np.array([p for e, _ in band["rim"] for p in m.ends[e]])
            along = (corners - centre) @ way
            on = {j for _, j in band["rim"]}
            if None in on or not all(m.flat[j] for j in on):
                return None
            facing = [float(m.normal[j] @ way) for j in on]
            if np.ptp(along) <= 2 * slack:
                if along.mean() <= line[-1][0] + slack:
                    return None
                z = float(along.mean())
                line.append((z, float(max(line[-1][1] + band["lean"] * (z - line[-1][0]), 0.0))))
                if all(abs(f) > 1 - 1e-6 for f in facing):
                    if len({f > 0 for f in facing}) != 1:
                        return None
                    end = facing[0] > 0
            elif len(on) == 1 and abs(facing[0]) > 0.3 and band["lean"] == 0:
                line.append((float(along.max()), line[-1][1]))
                end, slope = facing[0] > 0, (corners[0], m.normal[next(iter(on))])
            else:
                return None
        if end is not None:
            return {"at": centre, "way": way, "r": max(w for _, w in line), "h": line[-1][0], "hole": hole,
                    "open": (float(n @ way) < 0, end), "line": line, "slope": slope, "faces": frozenset(faces)}
        rows = band["rim"]


def _band(m: _Facets, rows, centre, way, start, slack: float, hole) -> dict | None:
    """The ring of facets next to a rim (rows: its edges, each with the facet there): those whose corners
    lie on one cylinder or cone round the axis. {"faces", "lean": how much the radius grows along the
    axis, "hole", "rim": its other rim, as rows with the faces beyond, "last": its furthest corner}."""
    z0, r0 = start

    def places(j):
        pts = m.corners(j)
        if pts is None or not m.flat[j]:
            return None
        d = pts - centre
        z = d @ way
        return z, np.linalg.norm(d - np.outer(z, way), axis=1), d.mean(0)

    lean = None
    for _, j in rows:
        at = places(j)
        if at is None:
            return None
        k = int(np.argmax(np.abs(at[0] - z0)))
        if at[0][k] - z0 > slack:
            each = (at[1][k] - r0) / (at[0][k] - z0)
            lean = each if lean is None or abs(each) < abs(lean) else lean
    if lean is None:
        return None
    if abs(lean) * max(float(places(j)[0].max()) - z0 for _, j in rows) <= 2 * slack:
        lean = 0.0
    steep = 1 / math.hypot(1, lean)

    def fits(j) -> bool:
        nonlocal hole
        if abs(abs(float(m.normal[j] @ way)) - abs(lean) * steep) > 0.55:
            return False  # (leans quite another way: the flat face it ends on, most likely)
        at = places(j)
        if at is None:
            return False
        z, r, mid = at
        if z.min() < z0 - 2 * slack or np.abs(r - r0 - lean * (z - z0)).max() * steep > 2 * slack:
            return False
        out = mid - way * float(mid @ way)
        size = np.linalg.norm(out)
        if size < 1e-9:
            return False
        looks = float(m.normal[j] @ (out / size - way * lean)) * steep
        if hole is None:
            hole = looks < 0
        return (-looks if hole else looks) > 0.85

    todo = {j for _, j in rows}
    if not all(fits(j) for j in todo):
        return None
    first = {e for e, _ in rows}
    faces, todo, rim, last = set(todo), list(todo), {}, (z0, r0)
    while todo:
        i = todo.pop()
        z, r, _ = places(i)
        k = int(np.argmax(z))
        last = max(last, (float(z[k]), float(r[k])))
        for e in m.edges[i]:
            if e in first:
                continue
            j = m.beyond(i, e)
            if j in faces:
                continue
            if j is not None and fits(j):
                faces.add(j)
                todo.append(j)
            else:
                rim[e] = j
    return {"faces": faces, "lean": lean, "hole": hole, "rim": [(e, j) for e, j in rim.items() if j not in faces],
            "last": last}


def _made_round(solid, tol: float) -> list:
    """The solid with a true cylinder in place of each many-sided hole and pin, and the rest of it
    simplified within `tol`."""
    t = _Faces(solid)
    groups = _rod_groups(t, round_walls(solid, t))
    got = _rounded(solid, t, groups, tol) if groups else None
    if got is None and len(groups) > 1:  # one of them won't do: as many as will
        good: list = []
        for g in groups:
            one = _rounded(solid, t, [*good, g], tol)
            if one is not None:
                got, good = one, [*good, g]
    return _simplified(solid, tol) if got is None else [got]


def _rod_groups(t: _Faces, rods: list[dict]) -> list[tuple]:
    """The rods that meet (a counterbore's two holes, a hole in a pin) together, each group with the
    faces that go with them: their walls, and faces with nothing but those beside them."""
    faces = _enclosed(t, set().union(*(r["faces"] for r in rods))) if rods else set()
    return [([r for r in rods if r["faces"] <= g], g) for g in _touching(t, faces)]


def _volume(line) -> float:
    return sum(math.pi / 3 * (b[0] - a[0]) * (a[1] ** 2 + a[1] * b[1] + b[1] ** 2) for a, b in zip(line, line[1:]))


def _turned(rod: dict, lo: float, hi: float):
    """The rod as a solid: its outline turned round its axis, its ends going on by lo and hi, and cut off
    along the face it ends on where that slopes."""
    from build123d import Axis, Face, Keep, Plane, Solid, Vector, Wire
    way, at, slope = rod["way"], rod["at"], rod["slope"]

    def on(end, inner, by):
        """An end point of the outline, moved by `by` along the axis the way the piece there runs."""
        return end[0] + by, max(end[1] + (end[1] - inner[1]) / (end[0] - inner[0]) * by, 0.0)

    line = rod["line"]
    past = hi + (0.1 * rod["r"] if slope is not None else 0.0)  # (more than wanted, to be cut off again)
    line = [on(line[0], line[1], -lo), *line[1:-1], on(line[-1], line[-2], past)]
    x = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
    x /= np.linalg.norm(x)
    corners = ([(line[0][0], 0.0)] if line[0][1] > 0 else []) + line + ([(line[-1][0], 0.0)] if line[-1][1] > 0 else [])
    face = Face(Wire.make_polygon([Vector(*(at + way * z + x * w)) for z, w in corners], close=True))
    out = Solid.revolve(face, 360, Axis(tuple(at), tuple(way)))
    if slope is not None:
        p, n = slope
        out = out.split(Plane(Vector(*(p + way * hi)), z_dir=Vector(*(n if float(n @ way) > 0 else -n))), keep=Keep.BOTTOM)
    return out.solids()[0]


def _rounded(solid, t: _Faces, groups: list[tuple], tol: float):
    """The solid with those groups of rods made round and the rest simplified, or None if that doesn't come
    out right."""
    from build123d import Plane, Solid, Vector
    rods = [r for some, _ in groups for r in some]

    def cylinder(rod, over: float):
        """...reaching `over` past the ends where it runs into the open (a pin: into the body)"""
        lo, hi = (over if end == rod["hole"] else 0.0 for end in rod["open"])
        if len(rod["line"]) == 2 and rod["slope"] is None and rod["line"][0][1] == rod["line"][1][1]:
            return Solid.make_cylinder(rod["r"], rod["h"] + lo + hi,
                                       Plane(Vector(*(rod["at"] - rod["way"] * lo)), z_dir=Vector(*rod["way"])))
        return _turned(rod, lo, hi)

    def built(out, over):
        try:
            for hole in (False, True):  # (pins first: a hole may be in one)
                tools = [cylinder(r, over) for r in rods if r["hole"] == hole]
                if tools and out is None:
                    out, *tools = tools
                if tools:
                    out = (out.cut(*tools) if hole else out.fuse(*tools)).clean()
            got = out.solids()
        except Exception:
            return None
        # no more than the slivers between the sides and the circle may come or go
        most = sum(_volume(r["line"]) for r in rods) * 0.05 + solid.area * tol
        if len(got) != 1 or not _good(got[0]) or abs(got[0].volume - solid.volume) > most + 1e-9:
            return None
        flat = sum(f.geom_type.name == "PLANE" for f in got[0].faces())
        sides = sum(len(r["faces"]) for r in rods)
        return got[0] if flat <= len(t.faces) - sides else None

    # without them first: their corners all touch the circle, which a cut there may stumble over
    faces = set().union(*(g for _, g in groups))
    if len(faces) == len(t.faces):  # nothing but them: a bar, a tube
        got = built(None, 0.0) if not all(r["hole"] for r in rods) else None
    else:
        gone = _defeatured(solid, {t.faces[i] for i in faces}, 0.0)
        plain = _simplified(gone, tol) if gone is not None else []
        got = built(plain[0], 0.01 * min(r["r"] for r in rods) + 2 * tol) if len(plain) == 1 else None
    return got if got is not None or tol else built(solid, 0.0)
