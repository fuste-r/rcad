"""2D sketches on a plane, solved with SolveSpace's libslvs."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from build123d import Compound, Edge, Face, Plane, Shape, Solid, Vector
from build123d.topology.shape_core import List_TopoDS_Shape
from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_IN, TopAbs_INTERNAL
from py_slvs import slvs

from .units import MM, Unit
from .expression_eval import _evaluate_expression
from .typed_values import evaluate_kept

BASE_GROUP, SKETCH_GROUP = 1, 2
REDUNDANT_OKAY = 5  # the solver's result when it solved but some constraints repeat others

# kind -> (what refs point at, needs a dimension value)
CONSTRAINT_KINDS = {
    "coincident": ("pp", False),
    "horizontal": ("l", False),
    "vertical": ("l", False),
    "phorizontal": ("pp", False),
    "pvertical": ("pp", False),
    "distance": ("pp", True),
    "spacing": ("pl", True),
    "parallel": ("ll", False),
    "perpendicular": ("ll", False),
    "equal": ("ll", False),
    "diameter": ("c", True),
    "fixed": ("p", False),
    "point_on_line": ("pl", False),
    "midpoint": ("pl", False),
    "point_on_circle": ("pc", False),
    "point_on_arc": ("pa", False),
    "radius": ("a", True),
    "tangent": ("la", False),  # a line and an arc that share an end point
    "tangent_arcs": ("aa", False),  # two arcs that share an end point
    "tangent_spline": ("ls", False),
    "point_on_spline": ("ps", False),  # a point held on a spline (one it doesn't run through)
    "point_on_ellipse": ("pe", False),  # a point held on an ellipse (an elliptical arc's whole ellipse)
    "touch_circle": ("lc", False),  # a line tangent to a circle anywhere (they needn't share a point)
    "touch_arc": ("la", False),  # the same with an arc's circle  # a spline leaves (or meets) a line at their shared end along it
    "expression": ("pp", True),
    "symmetry": ("ppl", False),
    "angle": ("ll", True),  # degrees between the lines' directions (start to end), 0 < angle < 180
    "equal_radius": ("cc", False),
    "equal_radius_ca": ("ca", False),
    "equal_radius_aa": ("aa", False),
    "radius_gap": ("cc", True),  # an offset circle: its radius differs from the first one's by the value (same centre)
    # a pattern's copies, tied to what they copy (no mark; the pattern's dimension drives them):
    "translate": ("pppp", False),  # q is p moved as b is from a
    "rotate": ("ppppp", False),  # q is p turned about c as b is from a: refs c, p, q, a, b
    "half_turn": ("ppp", False),  # q is p turned half round c: refs c, p, q
}

# what a dimension's value measures (its kept text is read as this)
QUANTITY = {"angle": "angle"}
EQUAL_RADIUS = ("equal_radius", "equal_radius_ca", "equal_radius_aa")

def reflect_point_across_line(p, a, b):
    """Reflect point p across the line from a to b (2D coordinates).

    p, a, b are (x, y) tuples/sequences.
    """
    ax, ay = a
    bx, by = b
    px, py = p
    dx = bx - ax
    dy = by - ay
    den = dx * dx + dy * dy
    if den == 0:
        return list(p)
    t = ((px - ax) * dx + (py - ay) * dy) / den
    foot_x = ax + t * dx
    foot_y = ay + t * dy
    return [2 * foot_x - px, 2 * foot_y - py]


def _mirror_points_across_line(points, a, b):
    """Return reflected coordinates for a list of points across line a-b."""
    return [reflect_point_across_line(p, a, b) for p in points]



@dataclass
class SketchPlane:
    origin: tuple[float, float, float]
    xdir: tuple[float, float, float]
    normal: tuple[float, float, float]

    @property
    def ydir(self):
        n, x = self.normal, self.xdir
        return (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0])

    def to3d(self, u: float, v: float):
        y = self.ydir
        return tuple(self.origin[i] + u * self.xdir[i] + v * y[i] for i in range(3))

    def to_uv(self, p):
        d = [p[i] - self.origin[i] for i in range(3)]
        y = self.ydir
        return (sum(d[i] * self.xdir[i] for i in range(3)), sum(d[i] * y[i] for i in range(3)))

    def b123d(self) -> Plane:
        return Plane(origin=self.origin, x_dir=self.xdir, z_dir=self.normal)


def standard_plane(name: str) -> SketchPlane:
    return {
        "XY": SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)),
        "XZ": SketchPlane((0, 0, 0), (1, 0, 0), (0, -1, 0)),
        "YZ": SketchPlane((0, 0, 0), (0, 1, 0), (1, 0, 0)),
    }[name]


@dataclass
class Constraint:
    kind: str
    refs: list[int]
    value: float | None = None
    expression: str | None = None  # text using variables, when not None: a dimension's value follows it
    group: str | None = None  # dimensions made together (an offset's distances): edited and shown as one

    def label(self, unit: Unit = MM) -> str:
        shown = None if self.value is None else (
            f"{round(self.value, 2):g}°" if QUANTITY.get(self.kind) == "angle" else unit.fmt(self.value))
        v = f" = {shown}" if shown is not None else ""
        if self.expression is not None and shown is not None:
            v = f" = {self.expression} ({shown})"
        return f"{self.kind} {self.refs}{v}"


@dataclass
class Sketch:
    plane: SketchPlane
    points: list[list[float]] = field(default_factory=list)
    lines: list[tuple[int, int]] = field(default_factory=list)
    circles: list[tuple[int, float]] = field(default_factory=list)  # (center point, radius)
    arcs: list[tuple[int, int, int]] = field(default_factory=list)  # (center, start, end), counter-clockwise
    # smooth curves through their points, in order; closed when the first point is also the last
    splines: list[tuple[int, ...]] = field(default_factory=list)
    # (centre, major-axis end, minor-axis end): the solver keeps the two axes square to each other;
    # an elliptical arc has two more, its start and end, and runs counter-clockwise between them
    ellipses: list[tuple[int, ...]] = field(default_factory=list)
    # words drawn as outlines: {"at": anchor point (the start of the baseline), "text", "size" (capital
    # height-ish, mm), "angle" (degrees), "font" ("sans" | "serif" | "mono"), "style" ("regular" | "bold" |
    # "italic")}; the letters make regions like any other closed curves
    texts: list[dict] = field(default_factory=list)
    # pictures to trace over, on the plane (never geometry): {"data": the file, base64, "name", "px": [w, h]
    # pixels, "u", "v" (its middle), "width" (mm; the height follows), "angle" (degrees), "opacity" (0-1)}
    images: list[dict] = field(default_factory=list)
    construction: set = field(default_factory=set)  # ("l" | "c" | "a" | "s" | "e" | "t", index): reference geometry, no regions
    constraints: list[Constraint] = field(default_factory=list)
    selection: list[tuple[float, float]] = field(default_factory=list)  # points inside the highlighted regions
    variables: dict[str, float] = field(default_factory=dict)  # expression variables
    projected: list = field(default_factory=list)  # model edges brought in: {"sig": edge signature, "item": [k, i]}
    status: str = "unsolved"
    dof: int = -1
    version: int = 0  # incremented on edit to enable shape caching
    failed: list = field(default_factory=list, repr=False, compare=False)  # constraints the last failed solve named
    _region_cache: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _spline_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _text_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # -- editing
    def add_point(self, u: float, v: float) -> int:
        self.points.append([u, v])
        return len(self.points) - 1

    def add_line(self, a: int, b: int) -> int:
        self.lines.append((a, b))
        return len(self.lines) - 1

    def add_circle(self, center: int, r: float) -> int:
        self.circles.append((center, r))
        return len(self.circles) - 1

    def add_arc(self, center: int, start: int, end: int) -> int:
        """An arc around `center` running counter-clockwise from `start` to `end` (radius: center to start)."""
        self.arcs.append((center, start, end))
        return len(self.arcs) - 1

    def add_ellipse(self, centre: int, major: int, minor: int, start: int | None = None,
                    end: int | None = None) -> int:
        """An ellipse round `centre`, one axis out to `major`, the other out to `minor` (square to it;
        whichever is longer is the major axis). With `start` and `end` (points on it): the elliptical
        arc counter-clockwise from start to end."""
        self.ellipses.append((centre, major, minor) if start is None else (centre, major, minor, start, end))
        return len(self.ellipses) - 1

    def ellipse_span(self, i: int) -> tuple[int, int] | None:
        """(start, end) points of elliptical arc i, or None for a whole ellipse."""
        e = self.ellipses[i]
        return (e[3], e[4]) if len(e) == 5 else None

    def ellipse_geometry(self, i: int):
        """((cu, cv), the radius toward the major point, the radius toward the minor point, the angle
        of the major point from the centre in radians)."""
        c, a, b = self.ellipses[i][:3]
        (cu, cv), (au, av) = self.points[c], self.points[a]
        return (cu, cv), math.dist(self.points[c], self.points[a]), math.dist(self.points[c], self.points[b]), \
            math.atan2(av - cv, au - cu)

    def ellipse_param(self, i: int, uv) -> float:
        """The ellipse's own angle (radians, 0..2π, counter-clockwise from the major point) of the spot
        on it nearest uv in direction (exact for a point on it)."""
        (cu, cv), ra, rb, ang = self.ellipse_geometry(i)
        du, dv = uv[0] - cu, uv[1] - cv
        x = du * math.cos(ang) + dv * math.sin(ang)
        y = -du * math.sin(ang) + dv * math.cos(ang)
        return math.atan2(y / max(rb, 1e-12), x / max(ra, 1e-12)) % (2 * math.pi)

    def ellipse_sweep(self, i: int) -> tuple[float, float]:
        """(start angle, end angle) of ellipse i, end > start; 0 to 2π for a whole one."""
        span = self.ellipse_span(i)
        if span is None:
            return 0.0, 2 * math.pi
        t0, t1 = (self.ellipse_param(i, self.points[p]) for p in span)
        return t0, t1 + 2 * math.pi if t1 <= t0 + 1e-12 else t1

    def ellipse_polyline(self, i: int, n: int = 96) -> list[tuple[float, float]]:
        """Points along ellipse i counter-clockwise: round from its major point back to it, or along an
        elliptical arc from its start to its end."""
        (cu, cv), ra, rb, ang = self.ellipse_geometry(i)
        ca, sa = math.cos(ang), math.sin(ang)
        return [(cu + ra * math.cos(t) * ca - rb * math.sin(t) * sa, cv + ra * math.cos(t) * sa + rb * math.sin(t) * ca)
                for t in np.linspace(*self.ellipse_sweep(i), n)]

    def ellipse_edge(self, i: int, whole: bool = False) -> Edge | None:
        """Ellipse i as an edge on the local plane (z = 0), or None if it has no size. An elliptical
        arc runs from its start to its end, unless `whole` (its whole ellipse)."""
        (cu, cv), ra, rb, ang = self.ellipse_geometry(i)
        if min(ra, rb) < 1e-9:
            return None
        if self.ellipse_span(i) is not None and not whole:
            t0, t1 = self.ellipse_sweep(i)
            if t1 - t0 < 1e-9:
                return None
            return Edge.make_ellipse(ra, rb, Plane(origin=(cu, cv, 0), x_dir=(math.cos(ang), math.sin(ang), 0),
                                                    z_dir=(0, 0, 1)), math.degrees(t0), math.degrees(t1))
        if rb > ra:  # the longer axis is the major one
            ra, rb, ang = rb, ra, ang + math.pi / 2
        return Edge.make_ellipse(ra, rb, Plane(origin=(cu, cv, 0), x_dir=(math.cos(ang), math.sin(ang), 0),
                                                z_dir=(0, 0, 1)))

    def add_text(self, at: int, text: str, size: float = 10.0, angle: float = 0.0, font: str = "sans",
                 style: str = "regular") -> int:
        self.texts.append({"at": at, "text": text, "size": float(size), "angle": float(angle), "font": font,
                           "style": style})
        return len(self.texts) - 1

    def text_faces(self, i: int) -> list[Face]:
        """Text i's letters as faces on the local plane (z = 0), holes and all; [] when it has none."""
        t = self.texts[i]
        u, v = self.points[t["at"]]
        key = (t["text"], t["size"], t["angle"], t["font"], t["style"], u, v)
        cache = self._text_cache
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[key] = text_outline(t["text"], t["size"], t["font"], t["style"], t["angle"], (u, v))
        return cache[key]

    def text_polylines(self, i: int) -> list[list[tuple[float, float]]]:
        """Text i's outlines as polylines on the local plane, for drawing and picking."""
        t = self.texts[i]
        key = ("poly", t["text"], t["size"], t["angle"], t["font"], t["style"], *self.points[t["at"]])
        cache = self._text_cache
        if key not in cache:
            tol = max(t["size"] / 200, 1e-3)
            out = []
            for f in self.text_faces(i):
                for w in f.wires():
                    for e in w.edges():
                        n = max(2, min(24, int(e.length / tol / 4) + 2))
                        out.append([(p.X, p.Y) for p in (e.position_at(k / (n - 1)) for k in range(n))])
            cache[key] = out
        return cache[key]

    def text_box(self, i: int) -> tuple[float, float, float, float] | None:
        """Text i's extent on the local plane (u0, v0, u1, v1)."""
        faces = self.text_faces(i)
        if not faces:
            return None
        bb = Compound(faces).bounding_box()
        return bb.min.X, bb.min.Y, bb.max.X, bb.max.Y

    def image_corners(self, k: int) -> list[tuple[float, float]]:
        """Image k's corners on the plane: bottom left, bottom right, top right, top left."""
        im = self.images[k]
        w = im["width"]
        h = w * im["px"][1] / max(im["px"][0], 1)
        c, s = math.cos(math.radians(im["angle"])), math.sin(math.radians(im["angle"]))
        return [(im["u"] + c * x - s * y, im["v"] + s * x + c * y)
                for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]

    def add_spline(self, pts) -> int:
        """A smooth curve through the points, in order (closed: the first point again at the end)."""
        pts = tuple(pts)
        if len(set(pts)) < 2:
            raise ValueError("a spline needs at least two points")
        self.splines.append(pts)
        return len(self.splines) - 1

    def spline_closed(self, i: int) -> bool:
        pts = self.splines[i]
        return len(pts) > 3 and pts[0] == pts[-1]

    def spline_tangents(self, i: int):
        """The directions the spline starts and ends along: a line it is tangent to at that end sets
        it (None: free)."""
        pts = self.splines[i]
        ends = [None, None]
        if self.spline_closed(i):
            return ends
        for c in self.constraints:
            if c.kind != "tangent_spline" or c.refs[1] != i or c.refs[0] >= len(self.lines):
                continue
            a, b = self.lines[c.refs[0]]
            for k, p in ((0, pts[0]), (1, pts[-1])):
                if p in (a, b):
                    o = b if p == a else a
                    d = np.subtract(self.points[p], self.points[o])  # along the line, out past p
                    n = float(np.linalg.norm(d))
                    if n > 1e-12:
                        ends[k] = tuple(d / n) if k == 0 else tuple(-d / n)
        return ends

    def spline_edge(self, i: int) -> Edge | None:
        """Spline i as an edge on the local plane (z = 0); None when its points have all met."""
        pts = self.splines[i]
        closed = self.spline_closed(i)
        uv = [tuple(self.points[p]) for p in (pts[:-1] if closed else pts)]
        tangents = self.spline_tangents(i)
        key = (tuple(uv), closed, tuple(tangents))
        if key in self._spline_cache:
            return self._spline_cache[key]
        clean = [q for k, q in enumerate(uv) if k == 0 or math.dist(q, uv[k - 1]) > 1e-9]
        if closed and len(clean) > 1 and math.dist(clean[0], clean[-1]) < 1e-9:
            clean.pop()
        edge = None
        if len(clean) >= (3 if closed else 2):
            v3 = [(u, v, 0.0) for u, v in clean]
            try:
                if closed:
                    edge = Edge.make_spline(v3, periodic=True)
                elif all(t is None for t in tangents):
                    edge = Edge.make_spline(v3)
                else:  # a free end takes the direction toward its neighbour, bent as the curve would be
                    free = Edge.make_spline(v3)
                    t0 = tangents[0] or tuple(free.tangent_at(0))[:2]
                    t1 = tangents[1] or tuple(free.tangent_at(1))[:2]
                    edge = Edge.make_spline(v3, tangents=[(*t0[:2], 0.0), (*t1[:2], 0.0)])
            except Exception:
                edge = None
        if len(self._spline_cache) > 256:
            self._spline_cache.clear()
        self._spline_cache[key] = edge
        return edge

    def spline_polyline(self, i: int, n: int = 96) -> list[tuple[float, float]]:
        """Points along spline i in sketch coordinates, from its start to its end."""
        e = self.spline_edge(i)
        if e is None:
            return [tuple(self.points[p]) for p in self.splines[i]]
        return [(q.X, q.Y) for q in (e @ t for t in np.linspace(0, 1, n))]

    def arc_geometry(self, i: int):
        """(center uv, radius, start angle, sweep) of arc i, angles in radians, sweep in (0, 2 pi]."""
        c, s, e = self.arcs[i]
        cu, cv = self.points[c]
        a0 = math.atan2(self.points[s][1] - cv, self.points[s][0] - cu)
        a1 = math.atan2(self.points[e][1] - cv, self.points[e][0] - cu)
        sweep = (a1 - a0) % (2 * math.pi)
        return (cu, cv), math.dist(self.points[c], self.points[s]), a0, sweep or 2 * math.pi

    def arc_polyline(self, i: int, n: int = 48) -> list[tuple[float, float]]:
        """Points along arc i in sketch coordinates, from its start to its end."""
        (cu, cv), r, a0, sweep = self.arc_geometry(i)
        return [(cu + r * math.cos(a0 + sweep * t), cv + r * math.sin(a0 + sweep * t))
                for t in np.linspace(0, 1, n)]

    def _constraint_points(self, c: Constraint) -> set:
        """The points constraint c holds, directly or through its lines, circles and arcs."""
        out = set()
        for t, r in zip(CONSTRAINT_KINDS[c.kind][0], c.refs):
            if t == "p":
                out.add(r)
            elif t == "l":
                out |= set(self.lines[r])
            elif t == "c":
                out.add(self.circles[r][0])
            elif t == "a":
                out |= set(self.arcs[r])
            elif t == "s":
                out |= set(self.splines[r])
        return out

    def clashing(self, new: list[Constraint]) -> list[int]:
        """Existing constraints that stop `new` from fitting: each one whose removal lets the sketch
        solve with `new` added. Only constraints sharing points with `new` are tried."""
        touched = set().union(*(self._constraint_points(c) for c in new))
        out = []
        for i, c in enumerate(self.constraints):
            if not self._constraint_points(c) & touched:
                continue
            trial = Sketch.from_dict(self.to_dict())
            trial.variables = self.variables
            trial.constraints = [x for j, x in enumerate(trial.constraints) if j != i] + \
                [Constraint(**asdict(x)) for x in new]
            try:
                if trial.solve():
                    out.append(i)
            except ValueError:
                pass
        return out

    def collapsed(self, tol: float = 1e-6) -> set:
        """Lines, circles and arcs shrunk to nothing, as ("l" | "c" | "a", index)."""
        out = {("l", i) for i, (a, b) in enumerate(self.lines) if math.dist(self.points[a], self.points[b]) < tol}
        out |= {("c", i) for i, (_, r) in enumerate(self.circles) if r < tol}
        out |= {("a", i) for i, (c, a, _) in enumerate(self.arcs) if math.dist(self.points[c], self.points[a]) < tol}
        out |= {("s", i) for i, pts in enumerate(self.splines)
                if max(math.dist(self.points[pts[0]], self.points[p]) for p in pts) < tol}
        out |= {("e", i) for i, (c, a, b, *_) in enumerate(self.ellipses)
                if min(math.dist(self.points[c], self.points[a]), math.dist(self.points[c], self.points[b])) < tol}
        return out

    def is_construction(self, kind: str, i: int) -> bool:
        return (kind, i) in self.construction

    def projected_items(self) -> set:
        """The lines, circles and arcs projected from model edges, as (kind, index)."""
        return {tuple(pr["item"]) for pr in self.projected}

    def projected_points(self) -> set:
        """The points of projected geometry (held where their edges fall)."""
        out = set()
        for k, i in self.projected_items():
            out |= {"l": lambda: set(self.lines[i]), "c": lambda: {self.circles[i][0]},
                    "a": lambda: set(self.arcs[i])}[k]()
        return out

    def set_construction(self, items, on: bool):
        for k, i in items:
            if k in ("l", "c", "a", "s", "e", "t"):
                (self.construction.add if on else self.construction.discard)((k, i))

    def add_rect(self, u0, v0, u1, v1):
        p = [self.add_point(u0, v0), self.add_point(u1, v0), self.add_point(u1, v1), self.add_point(u0, v1)]
        ls = [self.add_line(p[i], p[(i + 1) % 4]) for i in range(4)]
        self.constraints += [Constraint("horizontal", [ls[0]]), Constraint("horizontal", [ls[2]]),
                             Constraint("vertical", [ls[1]]), Constraint("vertical", [ls[3]])]

    def remove_constraint(self, i: int):
        del self.constraints[i]

    def delete(self, kind: str, idx: int):
        """Delete a point ('p'), line ('l'), circle ('c'), arc ('a') or spline ('s') with everything
        that depends on it. A spline loses a point it runs through (and goes with too few left)."""
        if kind == "p":
            for i in reversed(range(len(self.splines))):
                pts = self.splines[i]
                if idx not in pts:
                    continue
                closed = self.spline_closed(i)
                left = [p for p in (pts[:-1] if closed else pts) if p != idx]
                if len(left) < (3 if closed else 2):
                    self.delete("s", i)
                else:
                    self.splines[i] = tuple(left + [left[0]] if closed else left)
            for i in sorted((i for i, (a, b) in enumerate(self.lines) if idx in (a, b)), reverse=True):
                self.delete("l", i)
            for i in sorted((i for i, (c, _) in enumerate(self.circles) if c == idx), reverse=True):
                self.delete("c", i)
            for i in sorted((i for i, arc in enumerate(self.arcs) if idx in arc), reverse=True):
                self.delete("a", i)
            for i in sorted((i for i, e in enumerate(self.ellipses) if idx in e), reverse=True):
                self.delete("e", i)
            for i in sorted((i for i, t in enumerate(self.texts) if t["at"] == idx), reverse=True):
                self.delete("t", i)
            del self.points[idx]
            self.lines = [(a - (a > idx), b - (b > idx)) for a, b in self.lines]
            self.circles = [(c - (c > idx), r) for c, r in self.circles]
            self.arcs = [tuple(p - (p > idx) for p in arc) for arc in self.arcs]
            self.splines = [tuple(p - (p > idx) for p in sp) for sp in self.splines]
            self.ellipses = [tuple(p - (p > idx) for p in e) for e in self.ellipses]
            for t in self.texts:
                t["at"] -= t["at"] > idx
        elif kind == "t":
            del self.texts[idx]
        elif kind == "i":
            del self.images[idx]
        elif kind == "s":
            del self.splines[idx]
        elif kind == "e":
            del self.ellipses[idx]
        elif kind == "l":
            del self.lines[idx]
        elif kind == "c":
            del self.circles[idx]
        elif kind == "a":
            del self.arcs[idx]
        if kind != "p":
            self.construction = {(k, i - (k == kind and i > idx)) for k, i in self.construction
                                 if (k, i) != (kind, idx)}
            self.projected = [{**pr, "item": [pr["item"][0], pr["item"][1] - (pr["item"][0] == kind and pr["item"][1] > idx)]}
                              for pr in self.projected if pr["item"] != [kind, idx]]
        kept = []
        for c in self.constraints:
            types = CONSTRAINT_KINDS[c.kind][0]
            if any(t == kind and r == idx for t, r in zip(types, c.refs)):
                continue
            c.refs = [r - (t == kind and r > idx) for t, r in zip(types, c.refs)]
            kept.append(c)
        self.constraints = kept

    # -- solving
    def _arc_rings(self) -> set[int]:
        """Arcs that close a ring of arcs round one centre (a circle split into arcs): one per ring.
        Each arc holds its end at its start's radius, so round a ring the last of those repeats the rest."""
        parent: dict = {}

        def find(x):
            while parent.get(x, x) != x:
                x = parent[x]
            return x
        closing = set()
        for i, (c, a, b) in enumerate(self.arcs):
            ra, rb = find((c, a)), find((c, b))
            if ra == rb:
                closing.add(i)
            else:
                parent[ra] = rb
        return closing

    COPY_OF = {"symmetry": (0, 1), "translate": (0, 1), "rotate": (1, 2), "half_turn": (1, 2)}  # (from, to) refs

    def _copied_points(self) -> dict[int, int]:
        """Each point held as a copy (mirror image, pattern copy) of another -> that other point."""
        source = {}
        for c in self.constraints:
            if c.kind in self.COPY_OF:
                f, t = self.COPY_OF[c.kind]
                source[c.refs[t]] = c.refs[f]
                if c.kind in ("translate", "rotate"):  # its step runs from a point to that point's first copy
                    source.setdefault(c.refs[-1], c.refs[-2])
        return source

    def _arc_copies(self, arcs) -> set[int]:
        """Those of arcs (tuples of points, the last two their ends) that are copies of another of them
        point for point, a mirror image's ends swapped and points on the mirror line shared: what holds
        the original together holds the copy too."""
        source = self._copied_points()
        if not source:
            return set()
        known = {(*arc[:-2], frozenset(arc[-2:])): i for i, arc in enumerate(arcs) if arc}
        out = set()
        for i, arc in enumerate(arcs):
            if any(p in source for p in arc):
                of = [source.get(p, p) for p in arc]
                if known.get((*of[:-2], frozenset(of[-2:])), i) != i:
                    out.add(i)
        return out

    def _ellipse_copies(self) -> set[int]:
        """Ellipses whose three points are each held as a copy (mirror image, pattern copy) of the
        points of one other ellipse."""
        source = self._copied_points()
        owner = {p: k for k, e in enumerate(self.ellipses) for p in e[:3]}
        out = set()
        for k, e in enumerate(self.ellipses):
            origins = {owner.get(source.get(p)) for p in e[:3]}
            if len(origins) == 1 and None not in origins and origins != {k}:
                out.add(k)
        return out

    def _held_on_curves(self) -> list:
        """Points the solver can only hold on a curve round by round (it knows lines and circles):
        (key, point, edge, closed) for each point held on a spline or an ellipse (key: the
        constraint's index) and each elliptical arc's ends (key: ("span", arc, 3 or 4))."""
        out = []
        for ci, c in enumerate(self.constraints):
            if c.kind == "point_on_spline":
                p, i = c.refs
                if p in self.splines[i]:
                    raise ValueError("a point a spline runs through is on it already")
                edge = self.spline_edge(i)
                if edge is None:
                    raise ValueError("the spline has no shape")
                out.append((ci, p, edge, self.spline_closed(i)))
            elif c.kind == "point_on_ellipse":
                p, i = c.refs
                if p in self.ellipses[i][1:]:
                    raise ValueError("a point the ellipse runs through is on it already")
                edge = self.ellipse_edge(i, whole=True)
                if edge is None:
                    raise ValueError("the ellipse has no size")
                out.append((ci, p, edge, True))
        held = set()  # (a point that ends two arcs of one ellipse is held on it once)
        copies = self._arc_copies([e if len(e) == 5 else () for e in self.ellipses])
        for i, e in enumerate(self.ellipses):
            if len(e) == 5 and i not in copies and (edge := self.ellipse_edge(i, whole=True)) is not None:
                for which in (3, 4):
                    if (e[:3], e[which]) not in held:
                        held.add((e[:3], e[which]))
                        out.append((("span", i, which), e[which], edge, True))
        return out

    def _spline_holds(self) -> dict:
        """For each point held on a curve (see _held_on_curves): (its key ->) the spot of the curve
        nearest the point and the curve's direction there, or None for direction where the nearest
        spot is an open spline's end and the point lies beyond it (then it is held at that end)."""
        out = {}
        for key, p, edge, closed in self._held_on_curves():
            t, q, _ = nearest_on_edge(edge, self.points[p])
            d = edge.tangent_at(t)
            off_end = not closed and (t < 1e-9 or t > 1 - 1e-9)
            out[key] = (q, None if off_end else (d.X, d.Y))
        return out

    def solve(self, _open: set | None = None) -> bool:
        """Solve in place; on failure positions are left untouched and status explains why.
        (_open: arcs to give an end point of their own, to count the free movements of a sketch
        with rings of arcs; then nothing is changed but dof.)

        A point held on a spline or an ellipse (and an elliptical arc's ends) is held on the curve's
        tangent at the spot nearest it, and that is solved again from where things moved to until the
        point is on the curve itself (the solver knows lines and circles, not splines or ellipses)."""
        if _open is not None or not (any(c.kind in ("point_on_spline", "point_on_ellipse") for c in self.constraints)
                                     or any(len(e) == 5 for e in self.ellipses)):
            return self._solve(_open)
        before = [list(q) for q in self.points], list(self.circles)
        for _ in range(30):
            holds = self._spline_holds()  # (raises ValueError for a hold that can't be)
            if not self._solve(None, holds):
                self.points, self.circles = before
                return False
            far = max((nearest_on_edge(edge, self.points[p])[2] for _, p, edge, _ in self._held_on_curves()),
                      default=0.0)
            if far < 1e-7:
                return True
        self.points, self.circles = before
        self.status = "did not converge (a point held on a spline or an ellipse)"
        self.failed = [ci for ci, c in enumerate(self.constraints) if c.kind in ("point_on_spline", "point_on_ellipse")]
        return False

    def _solve(self, _open: set | None = None, holds: dict | None = None) -> bool:
        s = slvs.System()
        g0, g = BASE_GROUP, SKETCH_GROUP
        o = s.addPoint3dV(0, 0, 0, g0)
        wp = s.addWorkplane(o, s.addNormal3dV(1, 0, 0, 0, g0), g0)
        pts = [s.addPoint2dV(wp, u, v, g) for u, v in self.points]
        lines = [s.addLineSegment(pts[a], pts[b], g) for a, b in self.lines]
        n2 = s.addNormal2d(wp, g)
        held = self.projected_items()  # a projected circle's size is the edge's, not the solver's
        radii = [s.addDistanceV(r, g0 if ("c", i) in held else g) for i, (_, r) in enumerate(self.circles)]
        circles = [s.addCircle(pts[c], n2, radii[i], g) for i, (c, _) in enumerate(self.circles)]
        arcs = [s.addArcOfCircle(wp, pts[c], pts[a], s.addPoint2dV(wp, *self.points[b], g)
                                 if _open and i in _open else pts[b], g) for i, (c, a, b) in enumerate(self.arcs)]
        copies = self._ellipse_copies()
        squared = set()
        for k, (c, a, b, *_) in enumerate(self.ellipses):  # an ellipse's axes stay square to each other
            if k in copies or (c, a, b) in squared:
                continue  # (a mirror image or pattern copy of another, or arcs of one ellipse: once)
            squared.add((c, a, b))
            s.addPerpendicular(s.addLineSegment(pts[c], pts[a], g), s.addLineSegment(pts[c], pts[b], g), wp, g)
        handle_to_constraint = {}
        pinned_ends = 0  # points held on a spline, pinned at its end this round (one hold, not two)
        for ci, c in enumerate(self.constraints):
            r = c.refs
            k = c.kind
            if c.expression is not None and c.value is not None:  # a dimension typed with variables
                c.value = evaluate_kept(c.expression, self.variables, QUANTITY.get(k, "length"))
            if k == "coincident":
                h = s.addPointsCoincident(pts[r[0]], pts[r[1]], wp, g)
            elif k == "horizontal":
                h = s.addLineHorizontal(lines[r[0]], wp, g)
            elif k == "vertical":
                h = s.addLineVertical(lines[r[0]], wp, g)
            elif k == "phorizontal":
                h = s.addPointsHorizontal(pts[r[0]], pts[r[1]], wp, g)
            elif k == "pvertical":
                h = s.addPointsVertical(pts[r[0]], pts[r[1]], wp, g)
            elif k == "distance":
                h = s.addPointsDistance(c.value, pts[r[0]], pts[r[1]], wp, g)
            elif k == "spacing":
                # the solver's distance is signed (+: right of the line's direction): keep the point on
                # the side it is on now, whichever way round the line was drawn
                (ax, ay), (bx, by) = self.points[self.lines[r[1]][0]], self.points[self.lines[r[1]][1]]
                px, py = self.points[r[0]]
                left = (bx - ax) * (py - ay) - (by - ay) * (px - ax) > 0
                h = s.addPointLineDistance(-c.value if left else c.value, pts[r[0]], lines[r[1]], wp, g)
            elif k == "parallel":
                h = s.addParallel(lines[r[0]], lines[r[1]], wp, g)
            elif k == "perpendicular":
                h = s.addPerpendicular(lines[r[0]], lines[r[1]], wp, g)
            elif k == "equal":
                h = s.addEqualLength(lines[r[0]], lines[r[1]], wp, g)
            elif k == "diameter":
                h = s.addDiameter(c.value, circles[r[0]], g)
            elif k == "fixed":
                h = s.addWhereDragged(pts[r[0]], wp, g)
            elif k == "expression":
                if c.expression is None:
                    raise ValueError("expression constraint has no expression")
                val = _evaluate_expression(c.expression, self.variables)
                h = s.addPointsDistance(val, pts[r[0]], pts[r[1]], wp, g)
            elif k == "symmetry":
                p1, p2, axis = r
                p1_xy, p2_xy = self.points[p1], self.points[p2]
                axis_a, axis_b = self.lines[r[2]]
                if math.dist(p1_xy, reflect_point_across_line(p1_xy, self.points[axis_a], self.points[axis_b])) < 1e-9:
                    h = (
                        s.addPointsCoincident(pts[p1], pts[p2], wp, g),
                        s.addPointOnLine(pts[p1], lines[axis], wp, g),
                    )
                else:
                    pair_line = s.addLineSegment(pts[p1], pts[p2], g)
                    midpoint = s.addPoint2dV(wp, (p1_xy[0] + p2_xy[0]) / 2, (p1_xy[1] + p2_xy[1]) / 2, g)
                    h = (
                        s.addMidPoint(midpoint, pair_line, wp, g),
                        s.addPointOnLine(midpoint, lines[axis], wp, g),
                        s.addPerpendicular(pair_line, lines[axis], wp, g),
                    )
            elif k == "point_on_line":
                h = s.addPointOnLine(pts[r[0]], lines[r[1]], wp, g)
            elif k == "midpoint":
                h = s.addMidPoint(pts[r[0]], lines[r[1]], wp, g)
            elif k == "point_on_circle":
                h = s.addPointOnCircle(pts[r[0]], circles[r[1]], g)
            elif k == "point_on_arc":
                h = s.addPointOnCircle(pts[r[0]], arcs[r[1]], g)
            elif k == "radius":
                h = s.addDiameter(2 * c.value, arcs[r[0]], g)
            elif k == "tangent":
                shared = set(self.lines[r[0]]) & set(self.arcs[r[1]][1:])
                if not shared:
                    raise ValueError("a tangent line and arc must share an end point")
                h = s.addArcLineTangent(self.arcs[r[1]][2] in shared, arcs[r[1]], lines[r[0]], g)
            elif k == "tangent_arcs":
                (_, s1, e1), (_, s2, e2) = self.arcs[r[0]], self.arcs[r[1]]
                shared = {s1, e1} & {s2, e2}
                if not shared:
                    raise ValueError("tangent arcs must share an end point")
                p = shared.pop()
                h = s.addCurvesTangent(p == e1, p == e2, arcs[r[0]], arcs[r[1]], wp, g)
            elif k == "angle":
                h = s.addAngle(c.value, angle_turned(self, r[0], r[1]), lines[r[0]], lines[r[1]], wp, g)
            elif k == "translate":
                p, q, a, b = (pts[i] for i in r)
                step, first = s.addLineSegment(p, q, g), s.addLineSegment(a, b, g)
                h = (s.addParallel(step, first, wp, g), s.addEqualLength(step, first, wp, g))
            elif k == "rotate":
                cc, p, q, a, b = (pts[i] for i in r)
                cp, cq = s.addLineSegment(cc, p, g), s.addLineSegment(cc, q, g)
                ca, cb = s.addLineSegment(cc, a, g), s.addLineSegment(cc, b, g)
                h = (s.addEqualLength(cp, cq, wp, g), s.addEqualAngle(False, cp, cq, ca, cb, wp, g))
            elif k == "half_turn":
                cc, p, q = (pts[i] for i in r)
                h = s.addMidPoint(cc, s.addLineSegment(p, q, g), wp, g)
            elif k == "tangent_spline":
                if not set(self.lines[r[0]]) & {self.splines[r[1]][0], self.splines[r[1]][-1]}:
                    raise ValueError("a spline must end on the line it is tangent to")
                continue  # the spline's end direction follows the line: nothing for the solver
            elif k in ("point_on_spline", "point_on_ellipse"):
                if holds is None:
                    holds = self._spline_holds()
                q, d = holds[ci]
                spot = s.addPoint2dV(wp, *q, g0)  # (fixed for this round: see solve)
                if d is None:  # beyond an open end: at the end
                    h = s.addPointsCoincident(pts[r[0]], spot, wp, g)
                    pinned_ends += 1
                else:
                    along = s.addPoint2dV(wp, q[0] + d[0], q[1] + d[1], g0)
                    h = s.addPointOnLine(pts[r[0]], s.addLineSegment(spot, along, g0), wp, g)
            elif k in ("touch_circle", "touch_arc"):
                a, b = self.lines[r[0]]
                centre = self.circles[r[1]][0] if k == "touch_circle" else self.arcs[r[1]][0]
                curve = circles[r[1]] if k == "touch_circle" else arcs[r[1]]
                # q, the foot of the square from the centre to the line, lies on the curve
                (au, av), (bu, bv), (cu, cv) = self.points[a], self.points[b], self.points[centre]
                du, dv = bu - au, bv - av
                t = ((cu - au) * du + (cv - av) * dv) / max(du * du + dv * dv, 1e-300)
                q = s.addPoint2dV(wp, au + t * du, av + t * dv, g)
                h = (s.addPointOnLine(q, lines[r[0]], wp, g),
                     s.addPerpendicular(lines[r[0]], s.addLineSegment(pts[centre], q, g), wp, g),
                     s.addPointOnCircle(q, curve, g))
            elif k == "radius_gap":
                (c0, r0), (c1, r1) = self.circles[r[0]], self.circles[r[1]]
                if c0 != c1:
                    raise ValueError("an offset circle must share its original's centre")
                # a point on each circle level with the centre, on its right: their gap is the radii's
                cu, cv = self.points[c0]
                q0, q1 = s.addPoint2dV(wp, cu + r0, cv, g), s.addPoint2dV(wp, cu + r1, cv, g)
                h = (s.addPointOnCircle(q0, circles[r[0]], g), s.addPointOnCircle(q1, circles[r[1]], g),
                     s.addPointsHorizontal(pts[c0], q0, wp, g), s.addPointsHorizontal(pts[c0], q1, wp, g),
                     s.addPointsDistance(c.value, q0, q1, wp, g))
            elif k in EQUAL_RADIUS:
                curves = {"c": circles, "a": arcs}
                (t0, t1) = CONSTRAINT_KINDS[k][0]
                h = s.addEqualRadius(curves[t0][r[0]], curves[t1][r[1]], g)
            else:
                raise ValueError(f"unknown constraint {k}")
            for handle in h if isinstance(h, tuple) else (h,):
                handle_to_constraint[handle] = ci
        if holds is None and any(len(e) == 5 for e in self.ellipses):
            holds = self._spline_holds()
        for key, hold in (holds or {}).items():  # an elliptical arc's ends stay on its ellipse
            if isinstance(key, tuple):
                _, i, which = key
                (q, d), p = hold, self.ellipses[i][which]
                spot = s.addPoint2dV(wp, *q, g0)
                along = s.addPoint2dV(wp, q[0] + d[0], q[1] + d[1], g0)
                s.addPointOnLine(pts[p], s.addLineSegment(spot, along, g0), wp, g)

        res = s.solve(g, True)
        if _open is not None:
            self.dof = s.Dof - len(_open)  # each opened ring gained a free point with one hold
            return res == 0
        self.dof = s.Dof + pinned_ends
        rings = self._arc_rings() | self._arc_copies(self.arcs) if res == REDUNDANT_OKAY else set()
        if rings:
            res = 0  # solved; only the rings' and copies' own holds repeat (counted again below)
        if res != 0:
            bad = sorted({handle_to_constraint[h] for h in s.Failed if h in handle_to_constraint})
            self.failed = bad
            why = {1: "inconsistent", 2: "did not converge", 3: "too many unknowns",
                   REDUNDANT_OKAY: "some constraints repeat each other"}.get(res, f"error {res}")
            self.status = f"{why}" + (f" (constraints {bad})" if bad else "")
            return False
        for i, h in enumerate(pts):
            self.points[i] = [s.getParam(s.getEntityParam(h, k)).val for k in range(2)]
        self.circles = [(c, s.getParam(s.getEntityParam(radii[i], 0)).val) for i, (c, _) in enumerate(self.circles)]
        if rings and not self.solve(_open=rings):
            self.dof = -1  # (some other constraint repeats too: the count is unknown)
        self.status = ("fully constrained" if self.dof == 0 else f"{self.dof} DOF" if self.dof > 0
                       else "solved (some constraints repeat each other)")
        return True

    # -- profiles
    def _curves(self) -> list:
        """The sketch's lines and circles as edges on the local plane (z = 0)."""
        edges = []
        for i, (a, b) in enumerate(self.lines):
            (u0, v0), (u1, v1) = self.points[a], self.points[b]
            if math.hypot(u1 - u0, v1 - v0) > 1e-9 and ("l", i) not in self.construction:
                edges.append(Edge.make_line((u0, v0, 0), (u1, v1, 0)))
        for i, (c, r) in enumerate(self.circles):
            if r > 1e-9 and ("c", i) not in self.construction:
                u, v = self.points[c]
                edges.append(Edge.make_circle(r, Plane(origin=(u, v, 0))))
        for i, (c, a, b) in enumerate(self.arcs):
            if ("a", i) in self.construction:
                continue
            (cu, cv), r, a0, sweep = self.arc_geometry(i)
            if r < 1e-9 or math.dist(self.points[a], self.points[b]) < 1e-9:
                continue
            m = (cu + r * math.cos(a0 + sweep / 2), cv + r * math.sin(a0 + sweep / 2), 0)
            # through the end points exactly, so the arc meets lines that end there
            edges.append(Edge.make_three_point_arc((*self.points[a], 0), m, (*self.points[b], 0)))
        for i in range(len(self.splines)):
            if ("s", i) not in self.construction and (e := self.spline_edge(i)) is not None:
                edges.append(e)
        for i in range(len(self.ellipses)):
            if ("e", i) not in self.construction and (e := self.ellipse_edge(i)) is not None:
                edges.append(e)
        for i in range(len(self.texts)):
            if ("t", i) not in self.construction:
                edges += [e for f in self.text_faces(i) for e in f.edges()]
        return edges

    def regions(self) -> list["Region"]:
        """The smallest areas the sketch's curves enclose. Curves split each other where they cross, so
        overlapping shapes give one region per piece; open ends that enclose nothing are ignored."""
        key = (tuple(map(tuple, self.points)), tuple(self.lines), tuple(self.circles), tuple(self.arcs),
               tuple(self.splines), tuple(tuple(self.spline_tangents(i)) for i in range(len(self.splines))),
               tuple(self.ellipses), tuple(tuple(sorted(t.items())) for t in self.texts),
               frozenset(self.construction))
        if self._region_cache is None or self._region_cache[0] != key:
            self._region_cache = (key, _arrangement(self._curves()), {})
        return self._region_cache[1]

    def region_at(self, u: float, v: float) -> int | None:
        """Index into regions() of the region under (u, v); None over empty space."""
        for i, r in enumerate(self.regions()):
            if r.contains(u, v):
                return i
        return None

    def selected_regions(self) -> set[int]:
        return {i for p in self.selection if (i := self.region_at(*p)) is not None}

    def toggle_region(self, u: float, v: float, additive: bool) -> None:
        idx = self.region_at(u, v)
        if idx is None:
            if not additive:
                self.selection = []
            return
        if idx in self.selected_regions():
            self.selection = [p for p in self.selection if self.region_at(*p) != idx]
        else:
            self.selection = (self.selection if additive else []) + [(u, v)]

    def filled_regions(self) -> list[int]:
        """The regions used when none are picked: each separate outline flips between solid and hole,
        so a circle inside a rectangle is a hole, an island inside that is solid again, and shapes
        that overlap or are divided by lines are solid throughout."""
        regs = self.regions()
        cache = self._region_cache[2]
        if "filled" not in cache:
            groups = _outline_groups(regs)
            envelopes = [Face(_fuse([regs[i].face for i in g])[0].outer_wire()) for g in groups]
            cache["filled"] = [i for i, r in enumerate(regs)
                               if sum(_face_contains(env, *r.sample) for env in envelopes) % 2 == 1]
        return cache["filled"]

    def profile_faces(self, profiles: list | None = None) -> list[Face]:
        """Faces on the local plane for the regions under `profiles` (points in the sketch), or the
        filled regions when None. Neighbouring regions merge into one face."""
        regs = self.regions()
        if profiles is None:
            keep = self.filled_regions()
        else:
            keep = sorted({i for p in profiles if (i := self.region_at(*p)) is not None})
        return _fuse([regs[i].face for i in keep])

    def separate_shapes(self) -> list[Face]:
        """The filled faces, with each text's letters counted as one shape (they extrude together)."""
        faces = self.profile_faces()
        boxes = [b for t in range(len(self.texts)) if (b := self.text_box(t))]

        def in_text(f):
            c = f.center()
            return any(b[0] <= c.X <= b[2] and b[1] <= c.Y <= b[3] for b in boxes)

        lettered = [f for f in faces if in_text(f)]
        return [f for f in faces if not in_text(f)] + lettered[:1]

    def region_triangles(self, index: int) -> np.ndarray:
        """World-space triangles (N,3,3) filling region `index`, for highlighting."""
        local = self.regions()[index].triangles
        pl = self.plane
        o, x, y = np.array(pl.origin, float), np.array(pl.xdir, float), np.array(pl.ydir, float)
        return o + local[..., :1] * x + local[..., 1:2] * y

    MAX_TAPER = 80.0

    def solid(self, distance: float, profiles: list | None = None, taper: float = 0.0) -> Shape | None:
        """Extrude filled regions along the plane normal; `profiles` (points in the sketch) limits which ones.
        `taper` (degrees) leans the sides in toward the far end (out when negative; holes lean the
        other way, so the walls all draft the same way); raises ValueError when the sides would meet
        before the far end."""
        faces = self.profile_faces(profiles)
        if not faces or abs(distance) < 1e-9:
            return None
        if abs(taper) > self.MAX_TAPER:
            raise ValueError(f"the taper must be between -{self.MAX_TAPER:g}° and {self.MAX_TAPER:g}°")
        pl = self.plane.b123d()
        n = np.asarray(self.plane.normal, float)
        d = Vector(*(float(c) for c in n * distance))
        result = None
        for face in faces:
            face = pl.from_local_coords(face)
            if abs(taper) < 1e-9:
                solid = Solid.extrude(face, d)
            else:
                solid = self._tapered(face, d, n, distance, taper)
            result = solid if result is None else result.fuse(solid)
        return result

    @staticmethod
    def _tapered(face, d, n, distance: float, taper: float):
        too_steep = ValueError(f"the taper is too steep: the sides meet before the far end "
                               f"({abs(distance):g} mm)")
        try:
            solid = Solid.extrude_taper(face, d, taper)
        except Exception as e:  # the offset outline collapsed
            raise too_steep from e
        heights = [float(np.dot(np.array([v.X, v.Y, v.Z]), n)) for v in solid.vertices()]
        if not solid.is_valid or not heights or max(heights) - min(heights) < abs(distance) - 1e-6:
            raise too_steep  # it stopped at a point or ridge, short of the far end
        return solid

    # -- persistence
    def to_dict(self) -> dict:
        return {"plane": asdict(self.plane), "points": [list(p) for p in self.points], "lines": [list(l) for l in self.lines],
                "circles": [list(c) for c in self.circles], "arcs": [list(a) for a in self.arcs],
                **({"splines": [list(sp) for sp in self.splines]} if self.splines else {}),
                **({"ellipses": [list(e) for e in self.ellipses]} if self.ellipses else {}),
                **({"texts": [dict(t) for t in self.texts]} if self.texts else {}),
                **({"images": [dict(im) for im in self.images]} if self.images else {}),
                "construction": sorted([k, i] for k, i in self.construction),
                "constraints": [asdict(c) for c in self.constraints], "selection": [list(p) for p in self.selection],
                "version": self.version, **({"projected": [{"sig": pr["sig"], "item": list(pr["item"])} for pr in self.projected]}
                                             if self.projected else {})}

    @staticmethod
    def from_dict(d: dict) -> "Sketch":
        p = d["plane"]
        sk = Sketch(SketchPlane(tuple(p["origin"]), tuple(p["xdir"]), tuple(p["normal"])))
        sk.points = [list(p) for p in d["points"]]
        sk.lines = [tuple(l) for l in d["lines"]]
        sk.circles = [tuple(c) for c in d["circles"]]
        sk.arcs = [tuple(a) for a in d.get("arcs", [])]
        sk.splines = [tuple(sp) for sp in d.get("splines", [])]
        sk.ellipses = [tuple(e) for e in d.get("ellipses", [])]
        sk.texts = [dict(t) for t in d.get("texts", [])]
        sk.images = [dict(im) for im in d.get("images", [])]
        sk.construction = {(k, i) for k, i in d.get("construction", [])}
        sk.constraints = [Constraint(**c) for c in d["constraints"]]
        sk.selection = [tuple(p) for p in d.get("selection", [])]
        sk.projected = [{"sig": pr["sig"], "item": list(pr["item"])} for pr in d.get("projected", [])]
        sk.version = d.get("version", 0)
        return sk



@dataclass(eq=False)
class Region:
    """One enclosed area of a sketch, on the local plane (u, v, 0)."""
    face: Face
    sample: tuple[float, float]  # a point well inside it
    triangles: np.ndarray  # (N, 3, 3) local triangles, for highlighting

    def contains(self, u: float, v: float) -> bool:
        return _face_contains(self.face, u, v)


def _face_contains(face: Face, u: float, v: float) -> bool:
    c = BRepClass_FaceClassifier(face.wrapped, gp_Pnt(u, v, 0), 1e-7)
    return c.State() == TopAbs_IN


def _arrangement(edges: list) -> list[Region]:
    """Split a big face by every curve and keep the pieces that do not reach its border."""
    if not edges:
        return []
    bb = Compound(edges).bounding_box()
    size = 4 * max(bb.size.X, bb.size.Y, 1.0)
    cx, cy = (bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2
    big = Face.make_rect(size, size, Plane(origin=(cx, cy, 0)))
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(big.wrapped)
    for e in edges:
        tools.Append(e.wrapped)
    splitter = BRepAlgoAPI_Splitter()
    splitter.SetArguments(args)
    splitter.SetTools(tools)
    splitter.SetFuzzyValue(1e-7)
    splitter.Build()
    if not splitter.IsDone():
        return []
    border = size / 2 * 0.999
    regions = []
    for f in Compound(splitter.Shape()).faces():
        fb = f.bounding_box()
        if max(abs(fb.min.X - cx), abs(fb.max.X - cx), abs(fb.min.Y - cy), abs(fb.max.Y - cy)) > border:
            continue  # the outside
        # open curves poking into the region come back as internal edges: drop them
        holes = [w for w in f.inner_wires() if any(e.wrapped.Orientation() != TopAbs_INTERNAL for e in w.edges())]
        face = Face(f.outer_wire(), holes)
        if face.area < 1e-9:
            continue
        verts, tris = face.tessellate(0.05)
        v = np.array([[p.X, p.Y, p.Z] for p in verts], dtype=float)
        tri = v[np.array(tris, dtype=int)].reshape(-1, 3, 3)
        ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        big_tri = tri[int(np.argmax(np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])))]
        cu, cv = big_tri[:, :2].mean(axis=0)
        regions.append(Region(face, (float(cu), float(cv)), tri))
    return regions


def _outline_groups(regs: list[Region]) -> list[list[int]]:
    """Regions whose outer boundaries share an edge, grouped: each group is one separate outline."""
    parent = list(range(len(regs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict = {}
    for i, r in enumerate(regs):
        for e in r.face.outer_wire().edges():
            j = owner.setdefault(hash(e), i)
            parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(regs)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _fuse(faces: list[Face]) -> list[Face]:
    """Merge faces that touch into single faces without seams. Faces whose boxes are apart are left
    alone (merging re-fits curved outlines, letters' among them, a little)."""
    if len(faces) <= 1:
        return list(faces)
    boxes = [f.bounding_box() for f in faces]
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tol = 1e-6
    for i in range(len(faces)):
        for j in range(i):
            a, b = boxes[i], boxes[j]
            if (a.min.X <= b.max.X + tol and b.min.X <= a.max.X + tol
                    and a.min.Y <= b.max.Y + tol and b.min.Y <= a.max.Y + tol):
                parent[find(i)] = find(j)
    groups: dict[int, list[Face]] = {}
    for i, f in enumerate(faces):
        groups.setdefault(find(i), []).append(f)
    out = []
    for group in groups.values():
        out += group if len(group) == 1 else group[0].fuse(*group[1:]).clean().faces()
    return out


def angle_turned(sk: Sketch, l0: int, l1: int) -> bool:
    """Whether an angle between two lines is the other side of their directions (180° less it):
    lines that meet are measured at the corner, both away from the shared point, and one drawn
    into the corner runs the other way."""
    (a0, b0), (a1, b1) = sk.lines[l0], sk.lines[l1]
    shared = {a0, b0} & {a1, b1}
    if not shared:
        return False
    p = shared.pop()
    return (a0 == p) != (a1 == p)


def nearest_on_edge(edge, uv):
    """The point of `edge` nearest uv: (its normalized parameter 0..1, as `edge @ t` takes, the
    point, the distance)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(float(uv[0]), float(uv[1]), 0.0)).Vertex()
    x = BRepExtrema_DistShapeShape(edge.wrapped, v)
    x.Perform()
    q = x.PointOnShape1(1)
    try:  # (edge @ t measures t along the curve's length, not OpenCascade's own parameter)
        t = edge.param_at_point(Vector(q.X(), q.Y(), 0.0))
    except Exception:  # not quite on it: the nearer end
        t = 0.0 if math.dist((q.X(), q.Y()), tuple(edge @ 0)[:2]) < math.dist((q.X(), q.Y()), tuple(edge @ 1)[:2]) else 1.0
    return min(1.0, max(0.0, float(t))), (q.X(), q.Y()), x.Value()


def line_angle(sk: Sketch, l0: int, l1: int) -> float:
    """Degrees between two lines, 0 to 180: at their corner when they meet (as you see it), else
    between their directions (each from its start to its end)."""
    (a0, b0), (a1, b1) = sk.lines[l0], sk.lines[l1]
    d0 = np.subtract(sk.points[b0], sk.points[a0])
    d1 = np.subtract(sk.points[b1], sk.points[a1])
    n = float(np.linalg.norm(d0) * np.linalg.norm(d1))
    if n < 1e-12:
        return 0.0
    a = math.degrees(math.acos(max(-1.0, min(1.0, float(d0 @ d1) / n))))
    return 180.0 - a if angle_turned(sk, l0, l1) else a


def end_direction(sk: Sketch, p: int, prefer=None):
    """The line or arc ending at point p, and the unit direction it travels as it arrives there:
    (("l" | "a", index), (du, dv)), or None. `prefer` picks among several (the newest of a chain);
    otherwise an arc wins over lines, and the last-added one wins among equals."""
    cands = [("l", i) for i, ab in enumerate(sk.lines) if p in ab]
    cands += [("a", i) for i, (_, s, e) in enumerate(sk.arcs) if p in (s, e)]
    if not cands:
        return None
    item = prefer if prefer in cands else max(cands, key=lambda c: (c[0] == "a", c[1]))
    kind, i = item
    pu, pv = sk.points[p]
    if kind == "l":
        a, b = sk.lines[i]
        ou, ov = sk.points[b if p == a else a]
        d = math.hypot(pu - ou, pv - ov)
        return (item, ((pu - ou) / d, (pv - ov) / d)) if d > 1e-12 else None
    c, s, e = sk.arcs[i]
    cu, cv = sk.points[c]
    ang = math.atan2(pv - cv, pu - cu)
    ccw = (-math.sin(ang), math.cos(ang))  # arcs run counter-clockwise from s to e
    return item, (ccw if p == e else (-ccw[0], -ccw[1]))


def tangent_arc(start, direction, toward, radius=None, sweep=None):
    """The arc that leaves `start` heading along `direction` and bends round to `toward` (both in
    sketch coordinates): (center, end, signed radius (+: bends left), sweep in degrees), or None
    when `toward` is straight ahead or behind. A given radius or sweep (degrees) overrides the
    pointer's; the pointer still decides which way it bends."""
    su, sv = start
    tu, tv = direction
    nu, nv = -tv, tu  # to the left of the direction
    du, dv = toward[0] - su, toward[1] - sv
    side = du * nu + dv * nv
    if abs(side) < 1e-9 * max(1.0, math.hypot(du, dv)):
        return None
    r = (du * du + dv * dv) / (2 * side)
    if radius is not None and abs(radius) > 1e-9:
        r = math.copysign(abs(radius), side)
    cu, cv = su + nu * r, sv + nv * r
    turn = 1 if r > 0 else -1  # left: counter-clockwise
    a_s = math.atan2(sv - cv, su - cu)
    if sweep is None:
        a_p = math.atan2(toward[1] - cv, toward[0] - cu)
        sweep = math.degrees((a_p - a_s) * turn) % 360
    else:
        sweep = abs(sweep) % 360
    a_e = a_s + turn * math.radians(sweep)
    end = (cu + abs(r) * math.cos(a_e), cv + abs(r) * math.sin(a_e))
    return (cu, cv), end, r, sweep


FONTS = {"sans": "DejaVu Sans", "serif": "DejaVu Serif", "mono": "DejaVu Sans Mono"}
STYLES = ("regular", "bold", "italic")


def text_outline(text: str, size: float, font: str = "sans", style: str = "regular", angle: float = 0.0,
                 at=(0.0, 0.0)) -> list[Face]:
    """Letters as faces on the local plane: the (last line's) baseline starts at `at` and runs at
    `angle` degrees; lines are split by newlines. [] for blank text."""
    if not text.strip() or size <= 0:
        return []
    from build123d import Axis, FontStyle, TextAlign
    fs = {"regular": FontStyle.REGULAR, "bold": FontStyle.BOLD, "italic": FontStyle.ITALIC}.get(style, FontStyle.REGULAR)
    comp = Compound.make_text(text, size, font=FONTS.get(font, font), font_style=fs,
                              text_align=(TextAlign.LEFT, TextAlign.BOTTOM))
    out = []
    for f in comp.faces():
        if angle:
            f = f.rotate(Axis.Z, angle)
        out.append(f.translate((at[0], at[1], 0)))
    return out
