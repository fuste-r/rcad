"""Sketch shapes made in one go: a fillet that rounds the corner where two lines meet, a chamfer
that bevels it, and a regular polygon. Both are built from ordinary lines, arcs and constraints, so they stay what they are when
the sketch is dragged or dimensioned."""
from __future__ import annotations

import math

import numpy as np

from .sketch import Constraint, Sketch


def corner_lines(sk: Sketch, p: int) -> list[int]:
    """The lines that end at point p."""
    return [i for i, (a, b) in enumerate(sk.lines) if p in (a, b)]


def _uses(sk: Sketch, p: int) -> bool:
    """True if anything besides lines ends at p, or a constraint refers to p."""
    from .sketch import CONSTRAINT_KINDS
    if any(c == p for c, _ in sk.circles) or any(p in arc for arc in sk.arcs):
        return True
    return any(t == "p" and r == p for c in sk.constraints for t, r in zip(CONSTRAINT_KINDS[c.kind][0], c.refs))


def fillet_limit(sk: Sketch, p: int) -> tuple[list[int], float]:
    """(the two lines at corner p, the largest radius that fits them); raises ValueError if p is
    no corner of two lines."""
    lines = corner_lines(sk, p)
    if len(lines) != 2 or any(c == p for c, _ in sk.circles) or any(p in arc for arc in sk.arcs):
        raise ValueError("a fillet needs a corner where exactly two lines meet")
    P = np.asarray(sk.points[p], float)
    ends = [np.asarray(sk.points[a if b == p else b], float) for a, b in (sk.lines[i] for i in lines)]
    d = [(e - P) / max(float(np.linalg.norm(e - P)), 1e-12) for e in ends]
    half = math.acos(max(-1.0, min(1.0, float(d[0] @ d[1])))) / 2
    if half < 1e-6 or half > math.pi / 2 - 1e-6:
        raise ValueError("the two lines are in line: there is no corner to round")
    shortest = min(float(np.linalg.norm(e - P)) for e in ends)
    return lines, shortest * math.tan(half)


def fillet(sk: Sketch, p: int, r: float) -> int:
    """Round corner p with radius r: both lines are cut back and an arc tangent to both joins them,
    with a radius dimension. Returns the index of that dimension. The corner point stays (on both
    lines' extensions) if something else refers to it; otherwise it goes."""
    lines, most = fillet_limit(sk, p)
    if not r > 0:
        raise ValueError("the radius must be greater than zero")
    if r > most * (1 - 1e-9):
        raise ValueError(f"the radius is too big for these lines (at most {most:.4g} mm)")
    P = np.asarray(sk.points[p], float)
    ends = [np.asarray(sk.points[a if b == p else b], float) for a, b in (sk.lines[i] for i in lines)]
    d = [(e - P) / float(np.linalg.norm(e - P)) for e in ends]
    half = math.acos(max(-1.0, min(1.0, float(d[0] @ d[1])))) / 2
    t = r / math.tan(half)
    bis = (d[0] + d[1]) / float(np.linalg.norm(d[0] + d[1]))
    C = P + bis * (r / math.sin(half))
    T = [P + d[k] * t for k in range(2)]
    tp = [sk.add_point(*map(float, T[k])) for k in range(2)]
    c = sk.add_point(*map(float, C))
    for k, li in enumerate(lines):
        a, b = sk.lines[li]
        sk.lines[li] = (tp[k], b) if a == p else (a, tp[k])
    a0, a1 = T[0] - C, T[1] - C
    ccw = a0[0] * a1[1] - a0[1] * a1[0] > 0  # arcs run counter-clockwise from start to end
    arc = sk.add_arc(c, tp[0], tp[1]) if ccw else sk.add_arc(c, tp[1], tp[0])
    sk.constraints += [Constraint("tangent", [lines[0], arc]), Constraint("tangent", [lines[1], arc]),
                       Constraint("radius", [arc], float(r))]
    dim = len(sk.constraints) - 1
    if _uses(sk, p):  # it is dimensioned or held: keep it where the lines would meet
        sk.constraints += [Constraint("point_on_line", [p, lines[0]]), Constraint("point_on_line", [p, lines[1]])]
    else:
        sk.delete("p", p)
        dim = next(i for i, k in enumerate(sk.constraints) if k.kind == "radius" and k.refs == [arc])
    sk.version += 1
    return dim


def chamfer_lines(sk: Sketch, p: int) -> list[int]:
    """The two lines at corner p, the flatter one (nearer the sketch's horizontal) first, so every
    corner of an outline is cut the same way round."""
    def slope(i):
        a, b = sk.lines[i]
        du, dv = np.subtract(sk.points[b], sk.points[a])
        return (round(abs(dv) / max(math.hypot(du, dv), 1e-12), 9), i)
    return sorted(corner_lines(sk, p), key=slope)


def chamfer(sk: Sketch, p: int, d1: float, d2: float) -> tuple[int, int]:
    """Bevel corner p: both lines are cut back (d1 along the flatter line, d2 along the other) and a line joins the new ends. The corner point stays where the lines would meet,
    and the two cut-back distances are dimensions from it. Returns those dimensions' indices."""
    lines = chamfer_lines(sk, p)
    if len(lines) != 2 or any(c == p for c, _ in sk.circles) or any(p in arc for arc in sk.arcs) \
            or any(p in sp for sp in sk.splines):
        raise ValueError("a chamfer needs a corner where exactly two lines meet")
    if not (d1 > 0 and d2 > 0):
        raise ValueError("the distances must be greater than zero")
    P = np.asarray(sk.points[p], float)
    ends = [np.asarray(sk.points[a if b == p else b], float) for a, b in (sk.lines[i] for i in lines)]
    lengths = [float(np.linalg.norm(e - P)) for e in ends]
    d = [(e - P) / max(n, 1e-12) for e, n in zip(ends, lengths)]
    if abs(float(d[0][0] * d[1][1] - d[0][1] * d[1][0])) < 1e-9:
        raise ValueError("the two lines are in line: there is no corner to bevel")
    for want, n in ((d1, lengths[0]), (d2, lengths[1])):
        if want > n * (1 - 1e-9):
            raise ValueError(f"{want:g} mm is too far for a line {n:.4g} mm long")
    tp = [sk.add_point(*map(float, P + d[k] * dist)) for k, dist in enumerate((d1, d2))]
    for k, li in enumerate(lines):
        a, b = sk.lines[li]
        sk.lines[li] = (tp[k], b) if a == p else (a, tp[k])
    sk.add_line(tp[0], tp[1])
    sk.constraints += [Constraint("point_on_line", [p, lines[0]]), Constraint("point_on_line", [p, lines[1]]),
                       Constraint("distance", [p, tp[0]], float(d1)), Constraint("distance", [p, tp[1]], float(d2))]
    sk.version += 1
    n = len(sk.constraints)
    return n - 2, n - 1


def chamfer_sizes(sk: Sketch, p: int, d: float, angle: float, swap: bool = False) -> tuple[float, float]:
    """The two distances (first line, second line) of a chamfer at corner p that cuts d along the
    first line (the second, swapped) and leaves it at `angle` degrees (inside the cut-off corner)."""
    lines = chamfer_lines(sk, p)
    if len(lines) != 2:
        raise ValueError("a chamfer needs a corner where exactly two lines meet")
    P = np.asarray(sk.points[p], float)
    ends = [np.asarray(sk.points[a if b == p else b], float) for a, b in (sk.lines[i] for i in lines)]
    u = [(e - P) / max(float(np.linalg.norm(e - P)), 1e-12) for e in ends]
    corner = math.acos(max(-1.0, min(1.0, float(u[0] @ u[1]))))
    a = math.radians(angle)
    if not 0 < a < math.pi - corner - 1e-9:
        raise ValueError(f"the angle must be between 0° and {math.degrees(math.pi - corner):.4g}° here")
    other = d * math.sin(a) / math.sin(math.pi - corner - a)
    return (other, d) if swap else (d, other)


def polygon(sk: Sketch, centre: int, corner, n: int) -> tuple[int, list[int]]:
    """A regular n-sided polygon around point `centre` with a corner at `corner` (uv): its lines,
    with its corners on a construction circle and all sides equal. Returns (circle, corner points)."""
    if not 3 <= n <= 64:
        raise ValueError("a polygon has 3 to 64 sides")
    cu, cv = sk.points[centre]
    R = math.dist((cu, cv), corner)
    if R < 1e-9:
        raise ValueError("the polygon has no size")
    a0 = math.atan2(corner[1] - cv, corner[0] - cu)
    pts = [sk.add_point(cu + R * math.cos(a0 + 2 * math.pi * k / n), cv + R * math.sin(a0 + 2 * math.pi * k / n))
           for k in range(n)]
    ls = [sk.add_line(pts[k], pts[(k + 1) % n]) for k in range(n)]
    circle = sk.add_circle(centre, R)
    sk.set_construction([("c", circle)], True)
    sk.constraints += [Constraint("point_on_circle", [q, circle]) for q in pts]
    sk.constraints += [Constraint("equal", [ls[0], li]) for li in ls[1:]]
    sk.version += 1
    return circle, pts
