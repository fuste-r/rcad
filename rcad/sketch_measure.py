"""Measurements of a sketch selection, for the selection tag: where a point is, the distance between
points, from a point to a line or curve, lengths, the angle or gap between two lines, Ø and R."""
from __future__ import annotations

import math

from .sketch import Sketch
from .units import MM, Unit


def _num(unit: Unit, mm: float) -> str:
    return f"{round(mm / unit.mm, unit.decimals):g}"


def _deg(a: float) -> str:
    return f"{round(a, 2):g}°"


def _line(sk: Sketch, i: int):
    a, b = sk.lines[i]
    return sk.points[a], sk.points[b]


def _length(sk: Sketch, kind: str, i: int) -> float:
    if kind == "l":
        return math.dist(*_line(sk, i))
    if kind == "c":
        return 2 * math.pi * sk.circles[i][1]
    if kind == "a":
        _, r, _, sweep = sk.arc_geometry(i)
        return r * sweep
    e = sk.ellipse_edge(i) if kind == "e" else sk.spline_edge(i)
    return float(e.length) if e is not None else 0.0


def _to_line(p, a, b) -> float:
    """Distance from p to the (endless) line through a and b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return math.dist(p, a)
    return abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / n


def _centre_radius(sk: Sketch, kind: str, i: int):
    if kind == "c":
        c, r = sk.circles[i]
        return sk.points[c], r
    (cu, cv), r, _, _ = sk.arc_geometry(i)
    return (cu, cv), r


def measure(sk: Sketch, sel, unit: Unit = MM) -> list[str]:
    """Measurements for a sketch selection {(kind, index)}, or []."""
    try:
        return _measure(sk, sorted(sel), unit)
    except (IndexError, ValueError, TypeError):
        return []


def _measure(sk: Sketch, sel, unit: Unit) -> list[str]:
    pts = [i for k, i in sel if k == "p"]
    curves = [(k, i) for k, i in sel if k != "p"]
    if len(pts) == 1 and not curves:
        u, v = sk.points[pts[0]]
        x, y, z = (_num(unit, c) for c in sk.plane.to3d(u, v))
        return [f"U {_num(unit, u)} · V {_num(unit, v)} {unit.name}", f"X {x} · Y {y} · Z {z}"]
    if len(pts) == 2 and not curves:
        a, b = sk.points[pts[0]], sk.points[pts[1]]
        return [f"Distance {unit.fmt(math.dist(a, b))}",
                f"ΔU {_num(unit, abs(b[0] - a[0]))} ΔV {_num(unit, abs(b[1] - a[1]))} {unit.name}"]
    if len(pts) == 1 and len(curves) == 1:
        p = sk.points[pts[0]]
        k, i = curves[0]
        if k == "l":
            return [f"Distance {unit.fmt(_to_line(p, *_line(sk, i)))} (square to the line)"]
        if k in ("c", "a"):
            c, r = _centre_radius(sk, k, i)
            d = math.dist(p, c)
            return [f"Distance {unit.fmt(abs(d - r))} to the curve", f"{unit.fmt(d)} to its centre"]
        e = sk.ellipse_edge(i) if k == "e" else sk.spline_edge(i)
        if e is not None:
            from .sketch import nearest_on_edge
            return [f"Distance {unit.fmt(nearest_on_edge(e, p)[2])}"]
        return []
    if pts:
        return []
    if len(curves) == 1:
        k, i = curves[0]
        if k == "l":
            a, b = _line(sk, i)
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
            return [f"Length {unit.fmt(math.dist(a, b))}", f"at {_deg(ang)} to U"]
        if k == "c":
            r = sk.circles[i][1]
            return [f"Ø {unit.fmt(2 * r)}", f"Round {unit.fmt(2 * math.pi * r)}"]
        if k == "a":
            _, r, _, sweep = sk.arc_geometry(i)
            return [f"R {unit.fmt(r)}", f"Length {unit.fmt(r * sweep)}", _deg(math.degrees(sweep))]
        if k == "e":
            _, ra, rb, _ = sk.ellipse_geometry(i)
            what = "Round" if sk.ellipse_span(i) is None else "Length"  # (an elliptical arc: along it)
            return [f"Radii {unit.fmt(max(ra, rb))} × {unit.fmt(min(ra, rb))}", f"{what} {unit.fmt(_length(sk, k, i))}"]
        return [f"Length {unit.fmt(_length(sk, k, i))}"]
    if len(curves) == 2 and all(k == "l" for k, _ in curves):
        (a, b), (c, d) = _line(sk, curves[0][1]), _line(sk, curves[1][1])
        u = (b[0] - a[0], b[1] - a[1])
        w = (d[0] - c[0], d[1] - c[1])
        cross = u[0] * w[1] - u[1] * w[0]
        dot = u[0] * w[0] + u[1] * w[1]
        if abs(cross) <= 1e-9 * math.hypot(*u) * math.hypot(*w):
            return [f"Gap {unit.fmt(_to_line(c, a, b))} (parallel)"]
        ang = math.degrees(math.atan2(abs(cross), dot))
        return [f"Angle {_deg(min(ang, 180 - ang))}"]
    if len(curves) == 2 and all(k in ("c", "a") for k, _ in curves):
        (c1, r1), (c2, r2) = (_centre_radius(sk, *x) for x in curves)
        d = math.dist(c1, c2)
        if d < 1e-9:
            return [f"Gap {unit.fmt(abs(r1 - r2))} (concentric)"]
        return [f"Centres {unit.fmt(d)} apart"]
    return [f"Length {unit.fmt(sum(_length(sk, k, i) for k, i in curves))}"]
