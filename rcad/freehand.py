"""Freehand strokes cleaned up into sketch geometry.

A stroke (the pointer's path, in sketch coordinates) is evened out, split at its sharp corners,
and each stretch between corners becomes the simplest curve that follows it within the
tolerance: a line, else an arc, else a spline. A closed stroke that is round all the way becomes a
circle (or an ellipse, when it is round but drawn longer one way). Lines drawn nearly level or
upright are made exactly so and held there."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .sketch import Constraint, Sketch

CORNER_DEG = 50.0  # a turn this sharp (over a short stretch) is a corner
LEVEL_DEG = 4.0  # lines within this of level or upright are made exactly so
ROUND = 0.12  # how far (as a share of the radius) a closed stroke may stray from a circle and still be one


@dataclass
class Piece:
    kind: str  # "line" | "arc" | "spline" | "circle" | "ellipse"
    pts: list  # in the stroke's order. line: its ends; arc: its ends and its centre; spline: its points;
    # circle: centre and a point on it; ellipse: centre, major end, minor end; a loop: its points, closed
    ccw: bool = True  # arc: drawn counter-clockwise
    closed: bool = False  # spline: a loop


@dataclass
class Drawing:
    pieces: list  # end to end, in the stroke's order
    closed: bool = False  # the last piece ends where the first starts


@dataclass
class Result:
    items: list = field(default_factory=list)  # the new ("l" | "a" | "s" | "c" | "e", index) curves
    keep: list = field(default_factory=list)  # constraints to add one by one (horizontal, vertical)

    def describe(self) -> str:
        names = {"l": "line", "a": "arc", "s": "spline", "c": "circle", "e": "ellipse"}
        counts: dict[str, int] = {}
        for k, _ in self.items:
            counts[names[k]] = counts.get(names[k], 0) + 1
        return ", ".join(f"{n} {name}{'s' if n > 1 else ''}" for name, n in counts.items())


def _even(stroke, step: float) -> np.ndarray:
    """Points along the stroke `step` apart (the stroke's own ends kept), lightly smoothed."""
    s = np.asarray(stroke, float)
    keep = [s[0]]
    for q in s[1:]:
        if np.linalg.norm(q - keep[-1]) > 1e-12:
            keep.append(q)
    s = np.asarray(keep)
    if len(s) < 2:
        return s
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))])
    n = max(2, int(run[-1] / step) + 1)
    at = np.linspace(0, run[-1], n)
    out = np.column_stack([np.interp(at, run, s[:, 0]), np.interp(at, run, s[:, 1])])
    for _ in range(3):  # smoothed out (a hand's shake), ends left where they are
        if len(out) > 4:
            out[1:-1] = (out[:-2] + 2 * out[1:-1] + out[2:]) / 4
    return out


def _fit_circle(p: np.ndarray):
    """(centre, radius, the farthest any point is off it) of the circle nearest the points."""
    x, y = p[:, 0], p[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    c = np.array([d / 2, e / 2])
    r2 = f + c @ c
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    return c, r, float(np.abs(np.linalg.norm(p - c, axis=1) - r).max())


def _off_line(p: np.ndarray) -> float:
    a, b = p[0], p[-1]
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-12:
        return float(np.linalg.norm(p - a, axis=1).max())
    return float(np.abs((p[:, 0] - a[0]) * d[1] - (p[:, 1] - a[1]) * d[0]).max() / n)


def _turning(p: np.ndarray, w: int, closed: bool) -> np.ndarray:
    """How far (degrees) the stroke turns from w points before each point to w points after it."""
    n = len(p)
    out = np.zeros(n)
    for i in range(n):
        if closed:
            a, b = p[(i - w) % (n - 1)], p[(i + w) % (n - 1)]
        else:
            if i - w < 0 or i + w >= n:
                continue
            a, b = p[i - w], p[i + w]
        u, v = p[i] - a, b - p[i]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-12 or nv < 1e-12:
            continue
        out[i] = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))
    return out


def _corners(p: np.ndarray, w: int, closed: bool) -> list[int]:
    """Indices of the sharp corners: where the turning peaks above CORNER_DEG."""
    turn = _turning(p, w, closed)
    n = len(p) - (1 if closed else 0)
    found = []
    for i in range(n):
        if turn[i] < CORNER_DEG:
            continue
        lo, hi = i - w, i + w
        near = [turn[j % n] if closed else turn[j] for j in range(lo, hi + 1) if closed or 0 <= j < len(p)]
        gap = (lambda j: min(abs(i - j), n - abs(i - j))) if closed else (lambda j: abs(i - j))
        if turn[i] >= max(near) and not any(gap(j) <= w for j in found):
            found.append(i)
    return found


def _piece(p: np.ndarray, tol: float) -> Piece:
    """The simplest curve through this stretch (from its first point to its last) within tol."""
    if _off_line(p) <= tol:
        return Piece("line", [tuple(p[0]), tuple(p[-1])])
    fit = _fit_circle(p)
    if fit is not None:
        c, r, worst = fit
        if worst <= tol and r < 1e4 * tol:
            angles = [math.atan2(q[1] - c[1], q[0] - c[0]) for q in p]
            turn = sum((b - a + math.pi) % (2 * math.pi) - math.pi for a, b in zip(angles, angles[1:]))
            if math.radians(5) < abs(turn) < math.radians(350):
                return Piece("arc", [tuple(p[0]), tuple(p[-1]), tuple(c)], ccw=turn > 0)
    from .drawing_import import fit_spline
    pts = fit_spline([tuple(q) for q in p], tol, most=48) or [tuple(q) for q in p[:: max(1, len(p) // 24)]] + [tuple(p[-1])]
    return Piece("spline", pts)


def _round(p: np.ndarray, tol: float):
    """A closed stroke that is a circle or an ellipse, or None."""
    fit = _fit_circle(p)
    if fit is not None:
        c, r, worst = fit
        if worst <= max(tol, ROUND * r):
            return Piece("circle", [tuple(c), tuple(c + (r, 0))])
    c = p.mean(axis=0)
    q = p - c
    vals, vecs = np.linalg.eigh(np.cov(q.T))
    major, minor = vecs[:, 1], vecs[:, 0]
    a, b = np.abs(q @ major).max(), np.abs(q @ minor).max()
    if b < 1e-9:
        return None
    # how far the points are from the ellipse with those half-axes, measured along the radius
    k = np.hypot(q @ major / a, q @ minor / b)
    if np.abs(k - 1).max() <= max(ROUND, tol / b):
        return Piece("ellipse", [tuple(c), tuple(c + a * major), tuple(c + b * minor)])
    return None


def clean(stroke, tol: float) -> Drawing:
    """What a freehand stroke (sketch points in order) stands for; no pieces for one too short."""
    p = _even(stroke, tol / 2)
    if len(p) < 3:
        return Drawing([])
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    if length < 4 * tol:
        return Drawing([])
    closed = bool(np.linalg.norm(p[0] - p[-1]) < max(3 * tol, 0.08 * length) and length > 12 * tol)
    w = max(3, len(p) // 25)  # the stretch a corner's turn is measured over
    if closed:
        tail = len(p) - max(3, len(p) // 6)  # an overshoot past the start is cut off where it came nearest
        end = tail + int(np.argmin(np.linalg.norm(p[tail:] - p[0], axis=1)))
        p = p[:end + 1].copy()
        p[-1] = p[0]
        corners = _corners(p, w, True)
        whole = _round(p, tol) if len(corners) < 3 else None  # (a polygon is not a rough circle)
        if whole is not None:
            return Drawing([whole], True)
        if not corners:
            return Drawing([Piece("spline", _loop(p, tol), closed=True)], True)
        n = len(p) - 1
        start = corners[0]
        p = np.concatenate([p[start:n], p[:start + 1]])  # from the first corner round to it again
        cuts = [0] + [(c - start) % n for c in corners[1:]] + [n]
    else:
        cuts = [0] + _corners(p, w, False) + [len(p) - 1]
    kept = [cuts[0]]  # stretches shorter than a few tolerances are not pieces of their own
    for c in cuts[1:-1]:
        if c - kept[-1] >= 6:
            kept.append(c)
    if len(kept) > 1 and cuts[-1] - kept[-1] < 6:
        kept.pop()
    cuts = kept + [cuts[-1]]
    return Drawing([_piece(p[a:b + 1], tol) for a, b in zip(cuts, cuts[1:])], closed)


def _loop(p: np.ndarray, tol: float) -> list:
    from .drawing_import import fit_spline
    pts = [tuple(q) for q in p]
    return fit_spline(pts, tol, most=48) or pts[:: max(1, len(pts) // 24)] + [pts[0]]


def add(sk: Sketch, drawing: Drawing, construction: bool = False) -> Result:
    """Put the pieces in the sketch, each joined to the next at a shared point (and the last to
    the first when the drawing closes)."""
    res = Result()
    pieces = drawing.pieces
    open_ = [pc for pc in pieces if pc.kind in ("line", "arc", "spline") and not pc.closed]
    joints = [sk.add_point(*pc.pts[0]) for pc in open_]
    if open_:
        joints.append(joints[0] if drawing.closed else sk.add_point(*open_[-1].pts[1 if open_[-1].kind == "arc" else -1]))
    for k, pc in enumerate(open_):
        a, b = joints[k], joints[k + 1]
        if pc.kind == "line":
            i = sk.add_line(a, b)
            res.items.append(("l", i))
            (au, av), (bu, bv) = sk.points[a], sk.points[b]
            ang = math.degrees(math.atan2(abs(bv - av), abs(bu - au)))
            if ang < LEVEL_DEG:
                res.keep.append(Constraint("horizontal", [i]))
            elif ang > 90 - LEVEL_DEG:
                res.keep.append(Constraint("vertical", [i]))
        elif pc.kind == "arc":
            # the joints are its ends: its centre goes where both are as far as the fit's radius, on the drawn side
            s, _, c = pc.pts
            centre = _centre_for(sk.points[a], sk.points[b], math.dist(s, c), c)
            ci = sk.add_point(*centre)
            res.items.append(("a", sk.add_arc(ci, a, b) if pc.ccw else sk.add_arc(ci, b, a)))
        else:
            mids = [sk.add_point(*q) for q in pc.pts[1:-1]]
            res.items.append(("s", sk.add_spline([a, *mids, b])))
    for pc in pieces:
        if pc.kind == "circle":
            c, on = pc.pts
            res.items.append(("c", sk.add_circle(sk.add_point(*c), math.dist(c, on))))
        elif pc.kind == "ellipse":
            res.items.append(("e", sk.add_ellipse(*(sk.add_point(*q) for q in pc.pts))))
        elif pc.kind == "spline" and pc.closed:
            idx = [sk.add_point(*q) for q in pc.pts[:-1]]
            res.items.append(("s", sk.add_spline(idx + [idx[0]])))
    if construction:
        sk.construction |= set(res.items)
    return res


def _centre_for(a, b, r, near):
    """The centre of the circle of radius r through a and b nearest `near` (the midpoint when a and
    b are farther apart than 2r)."""
    a, b, near = np.asarray(a, float), np.asarray(b, float), np.asarray(near, float)
    m = (a + b) / 2
    d = np.linalg.norm(b - a)
    if d < 1e-12:
        return tuple(near)
    h = math.sqrt(max(r * r - (d / 2) ** 2, 0.0))
    n = np.array([-(b - a)[1], (b - a)[0]]) / d
    c1, c2 = m + h * n, m - h * n
    return tuple(c1 if np.linalg.norm(c1 - near) <= np.linalg.norm(c2 - near) else c2)
