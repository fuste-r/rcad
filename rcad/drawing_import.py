"""2D drawings brought into a sketch: DXF (lines, circles, arcs, polylines with their bulges, block
inserts; ellipses and splines as short lines) and SVG (straight paths and shapes, circles and round
arcs as such; Bézier curves and ellipses as short lines). Everything is converted to millimetres.

A drawing is read into plain geometry, then placed into a sketch (scaled and moved), with ends that
meet joined into one point so closed outlines become regions."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

FORMATS = {".dxf": "dxf", ".svg": "svg"}
CURVE_TOL = 0.02  # mm: how far the short lines standing in for a curve may stray from it
MAX_ITEMS = 20000
# DXF $INSUNITS -> mm (0, unitless, is taken as mm)
DXF_UNITS = {0: 1.0, 1: 25.4, 2: 304.8, 3: 1609344.0, 4: 1.0, 5: 10.0, 6: 1000.0, 8: 25.4e-6, 9: 25.4e-3,
             10: 914.4, 11: 1e-7, 12: 1e-6, 13: 1e-3, 14: 100.0}


@dataclass
class Drawing:
    """Geometry in mm, in the sketch's u, v (y up). Arcs run counter-clockwise from a0 to a1 (radians)."""
    name: str = ""
    lines: list = field(default_factory=list)  # ((u, v), (u, v), construction)
    circles: list = field(default_factory=list)  # ((u, v), r, construction)
    arcs: list = field(default_factory=list)  # ((u, v), r, a0, a1, construction)
    approximated: int = 0  # curves stood in for by short lines

    def count(self) -> int:
        return len(self.lines) + len(self.circles) + len(self.arcs)

    def bounds(self):
        xs, ys = [], []
        for a, b, _ in self.lines:
            xs += [a[0], b[0]]
            ys += [a[1], b[1]]
        for c, r, _ in self.circles:
            xs += [c[0] - r, c[0] + r]
            ys += [c[1] - r, c[1] + r]
        for c, r, a0, a1, _ in self.arcs:  # its ends, and the sides of its circle it passes
            turns = [a0, a1] + [q * math.pi / 2 for q in range(math.ceil(a0 / (math.pi / 2)),
                                                                 math.floor(a1 / (math.pi / 2)) + 1)]
            xs += [c[0] + r * math.cos(a) for a in turns]
            ys += [c[1] + r * math.sin(a) for a in turns]
        return (min(xs), min(ys), max(xs), max(ys)) if xs else (0.0, 0.0, 0.0, 0.0)

    def add_polyline(self, pts, construction=False):
        for a, b in zip(pts, pts[1:]):
            if math.dist(a, b) > 1e-9:
                self.lines.append((tuple(a), tuple(b), construction))

    def add_arc(self, c, r, a0, a1, construction=False):
        """Counter-clockwise from a0 to a1; a full turn is a circle."""
        if r <= 1e-9:
            return
        sweep = (a1 - a0) % (2 * math.pi)
        if sweep < 1e-9 or abs(sweep - 2 * math.pi) < 1e-9:
            self.circles.append((tuple(c), r, construction))
        else:
            self.arcs.append((tuple(c), r, a0, a0 + sweep, construction))


def read(path: str) -> Drawing:
    """The drawing in a DXF or SVG file; raises ValueError if it can't be read or holds nothing to use."""
    base = os.path.basename(path)
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    if fmt is None:
        raise ValueError(f"rCad can't import {base} into a sketch: only DXF and SVG drawings")
    try:
        d = _read_dxf(path) if fmt == "dxf" else _read_svg(path)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"{base} couldn't be read as {fmt.upper()} ({e or type(e).__name__})") from e
    d.name = base
    if not d.count():
        raise ValueError(f"{base} has no lines, circles or arcs to bring in")
    if d.count() > MAX_ITEMS:
        raise ValueError(f"{base} has {d.count()} pieces: more than {MAX_ITEMS}")
    return d


# -- DXF
def _read_dxf(path: str) -> Drawing:
    import ezdxf
    try:
        doc = ezdxf.readfile(path)
    except (OSError, ezdxf.DXFStructureError) as e:
        raise ValueError(f"{os.path.basename(path)} couldn't be read as DXF ({e})") from e
    k = DXF_UNITS.get(int(doc.header.get("$INSUNITS", 0)), 1.0)
    d = Drawing()
    for e in doc.modelspace():
        _dxf_entity(d, e, k, 0)
    return d


def _flip(e) -> bool:
    """An entity drawn from below (extrusion -Z): its x is mirrored."""
    ex = getattr(e.dxf, "extrusion", None)
    return ex is not None and ex[2] < 0


def _dxf_entity(d: Drawing, e, k: float, depth: int):
    t = e.dxftype()
    cons = "construction" in str(getattr(e.dxf, "layer", "")).lower()
    if t == "LINE":
        s, f = e.dxf.start, e.dxf.end
        d.add_polyline([(s[0] * k, s[1] * k), (f[0] * k, f[1] * k)], cons)
    elif t in ("CIRCLE", "ARC"):
        c, r = e.dxf.center, e.dxf.radius * k
        cx, cy = c[0] * k, c[1] * k
        if t == "CIRCLE":
            d.circles.append(((-cx if _flip(e) else cx, cy), r, cons))
            return
        a0, a1 = math.radians(e.dxf.start_angle), math.radians(e.dxf.end_angle)
        if _flip(e):  # mirrored: angles go the other way round
            cx, a0, a1 = -cx, math.pi - a1, math.pi - a0
        d.add_arc((cx, cy), r, a0, a1, cons)
    elif t in ("LWPOLYLINE", "POLYLINE"):
        if t == "POLYLINE" and not e.is_2d_polyline:
            _approximate(d, e, k, cons)
            return
        from ezdxf.math import bulge_to_arc
        pts = [(v[0], v[1], v[4] if len(v) > 4 else 0.0) for v in e.get_points("xyseb")] if t == "LWPOLYLINE" \
            else [(v.dxf.location[0], v.dxf.location[1], v.dxf.bulge) for v in e.vertices]
        closed = e.closed if t == "LWPOLYLINE" else e.is_closed
        if closed and pts:
            pts.append((pts[0][0], pts[0][1], 0.0))
        flip = -1 if _flip(e) else 1
        for (x0, y0, b), (x1, y1, _) in zip(pts, pts[1:]):
            p0, p1 = (flip * x0 * k, y0 * k), (flip * x1 * k, y1 * k)
            if abs(b) < 1e-12:
                d.add_polyline([p0, p1], cons)
                continue
            b *= flip  # mirroring turns the arc the other way
            c, a0, a1, r = bulge_to_arc(p0, p1, b)  # counter-clockwise from a0 to a1
            d.add_arc((c[0], c[1]), r, a0, a1, cons)
    elif t == "INSERT" and depth < 8:
        for v in e.virtual_entities():
            if not getattr(v.dxf, "layer", "") or v.dxf.layer == "0":
                v.dxf.layer = e.dxf.layer
            _dxf_entity(d, v, k, depth + 1)
    elif t in ("ELLIPSE", "SPLINE"):
        _approximate(d, e, k, cons)


def _approximate(d: Drawing, e, k: float, cons: bool):
    from ezdxf import path as ezpath
    try:
        pts = [(p[0] * k, p[1] * k) for p in ezpath.make_path(e).flattening(CURVE_TOL / max(k, 1e-9))]
    except Exception:
        return
    d.add_polyline(pts, cons)
    d.approximated += 1


# -- SVG
def _read_svg(path: str) -> Drawing:
    from svgelements import SVG, Arc, Circle, Close, Ellipse, Line, Move, Path, Shape
    from svgelements import Length
    svg = SVG.parse(path, ppi=96.0)  # transforms applied; sizes in px (96 per inch)
    # svgelements' own mm-to-px factor is a touch off 96 / 25.4: a page sized in mm or cm is undone
    # with it, so its sizes come back exact
    sized = str(svg.values.get("width", "")).strip().lower()
    mm = 1 / Length("1mm").value(ppi=96.0) if sized.endswith(("mm", "cm")) else 25.4 / 96.0
    d = Drawing()

    def uv(p):
        return (p.x * mm, -p.y * mm)  # SVG's y runs down the page

    for el in svg.elements():
        if not isinstance(el, Shape):
            continue
        if isinstance(el, (Circle, Ellipse)) and not isinstance(el, Path):
            if el.values.get("visibility") == "hidden":
                continue
            seg = Path(el)
            arcs = [s for s in seg if isinstance(s, Arc)]
            if arcs and _round(arcs[0]):
                a = arcs[0]
                d.circles.append((uv(a.center), abs(a.rx) * mm, False))
                continue
        p = Path(el) if not isinstance(el, Path) else el
        p = p.reify() if hasattr(p, "reify") else p
        run, start = [], None
        for s in p:
            if isinstance(s, Move):
                d.add_polyline(run)
                run, start = [uv(s.end)], uv(s.end)
            elif isinstance(s, (Line, Close)):
                if s.start is None or s.end is None:
                    continue
                if not run:
                    run = [uv(s.start)]
                run.append(uv(s.end))
                if isinstance(s, Close) and start is not None and run[-1] != start:
                    run.append(start)
            elif isinstance(s, Arc) and _round(s):
                d.add_polyline(run)
                c, r = uv(s.center), abs(s.rx) * mm
                st, en = uv(s.start), uv(s.end)
                a0 = math.atan2(st[1] - c[1], st[0] - c[0])
                a1 = math.atan2(en[1] - c[1], en[0] - c[0])
                if s.sweep > 0:  # clockwise on the page: counter-clockwise once y is flipped
                    a0, a1 = a1, a0
                if abs(abs(s.sweep) - 2 * math.pi) < 1e-9:
                    d.circles.append((c, r, False))
                else:
                    d.add_arc(c, r, a0, a1)
                run = [en]
            else:  # Bézier curves and squashed arcs: short lines
                if s.start is None or s.end is None:
                    continue
                if not run:
                    run = [uv(s.start)]
                n = max(2, min(400, int(math.ceil(s.length(error=1e-4) * mm / max(CURVE_TOL * 20, 1e-6)))))
                run += [uv(s.point(i / n)) for i in range(1, n + 1)]
                d.approximated += 1
        d.add_polyline(run)
    return d


def _round(arc) -> bool:
    """An SVG arc that is a true circular arc (not squashed or skewed by a transform)."""
    try:
        return abs(abs(arc.rx) - abs(arc.ry)) <= 1e-6 * max(abs(arc.rx), 1e-9)
    except Exception:
        return False


# -- into a sketch
def place(sk, d: Drawing, scale: float = 1.0, du: float = 0.0, dv: float = 0.0) -> set:
    """Add the drawing to sketch `sk`, scaled about the origin and moved; ends that meet become one
    point. Returns the items added, as (kind, index)."""
    if scale <= 0:
        raise ValueError("the scale has to be more than 0")
    x0, y0, x1, y1 = d.bounds()
    tol = max(1e-9, 1e-7 * max(x1 - x0, y1 - y0, 1.0)) * scale
    grid: dict = {}

    def point(p):
        u, v = p[0] * scale + du, p[1] * scale + dv
        key = (round(u / tol), round(v / tol))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                i = grid.get((key[0] + dx, key[1] + dy))
                if i is not None and math.dist(sk.points[i], (u, v)) <= tol:
                    return i
        i = sk.add_point(u, v)
        grid[key] = i
        return i

    added = set()
    for a, b, cons in d.lines:
        i, j = point(a), point(b)
        if i != j:
            k = sk.add_line(i, j)
            added.add(("l", k))
            if cons:
                sk.construction.add(("l", k))
    for c, r, cons in d.circles:
        k = sk.add_circle(sk.add_point(c[0] * scale + du, c[1] * scale + dv), r * scale)
        added.add(("c", k))
        if cons:
            sk.construction.add(("c", k))
    for c, r, a0, a1, cons in d.arcs:
        centre = sk.add_point(c[0] * scale + du, c[1] * scale + dv)
        s = point((c[0] + r * math.cos(a0), c[1] + r * math.sin(a0)))
        e = point((c[0] + r * math.cos(a1), c[1] + r * math.sin(a1)))
        if s == e:
            continue
        k = sk.add_arc(centre, s, e)
        added.add(("a", k))
        if cons:
            sk.construction.add(("a", k))
    sk.version += 1
    return added
