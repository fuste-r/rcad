"""Moving, turning and scaling sketch items, linear and circular sketch patterns, and mirroring.

A move changes the points (and, scaled, the sizes that measure them) and keeps the constraints that
still hold; the solver then settles the rest. A pattern adds copies tied to what they copy by
translate / rotate / half_turn relations, so a change to the original carries to every copy; one
dimension (the spacing, or the angle between the first two) drives the whole pattern."""
from __future__ import annotations

import math

from .sketch import Constraint, Sketch, reflect_point_across_line


class TransformError(ValueError):
    pass


MAX_COPIES = 200


def item_points(sk: Sketch, items) -> list[int]:
    """The points the selected items use, in order: lone points, line ends, circle centres, arc
    centres and ends."""
    out: list[int] = []
    for k, i in sorted(items):
        pts = {"p": lambda: [i], "l": lambda: list(sk.lines[i]), "c": lambda: [sk.circles[i][0]],
               "a": lambda: list(sk.arcs[i]), "s": lambda: list(sk.splines[i]), "e": lambda: list(sk.ellipses[i]),
               "t": lambda: [sk.texts[i]["at"]]}.get(k, list)()  # (a reference image has no points)
        out += [p for p in pts if p not in out]
    return out


def centre_of(sk: Sketch, pts) -> tuple[float, float]:
    """The middle of the points' bounding box."""
    us = [sk.points[p][0] for p in pts]
    vs = [sk.points[p][1] for p in pts]
    return (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2


def _turn(u, v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return c * u - s * v, s * u + c * v


# -- move, rotate, scale

def transform(sk: Sketch, items, dx=0.0, dy=0.0, angle=0.0, scale=1.0, centre=None) -> list[str]:
    """Scale and turn the items about `centre` (their middle by default), then move them by
    (dx, dy). Dimensions on what is scaled scale with it; horizontal and vertical marks that no
    longer hold after a turn are swapped or dropped. Returns the names of dropped constraints."""
    if scale <= 0:
        raise TransformError("the scale must be greater than zero")
    pts = item_points(sk, items)
    if not pts:
        raise TransformError("select sketch items to move")
    cu, cv = centre if centre is not None else centre_of(sk, pts)
    for p in pts:
        u, v = sk.points[p]
        u, v = _turn((u - cu) * scale, (v - cv) * scale, angle)
        sk.points[p] = [cu + u + dx, cv + v + dy]
    moved = set(pts)
    circles = {i for k, i in items if k == "c"}
    sk.circles = [(c, r * scale if i in circles else r) for i, (c, r) in enumerate(sk.circles)]
    for i in {i for k, i in items if k == "t"}:  # text turns and grows with what it is moved with
        t = sk.texts[i]
        t["size"] *= scale
        t["angle"] = (t["angle"] + angle + 180) % 360 - 180
    dropped = []
    quarter = round(angle / 90)
    square = abs(angle - 90 * quarter) < 1e-9  # a turn by whole quarters keeps lines square
    kept = []
    for c in sk.constraints:
        held = _held_points(sk, c)
        inside = held <= moved
        if abs(scale - 1) > 1e-12 and inside and c.value is not None and c.kind != "angle":
            c.value *= scale
            if c.expression is not None:
                c.expression = f"({c.expression})*{scale:g}"
        if inside and c.kind in ("horizontal", "vertical", "phorizontal", "pvertical") and abs(angle) > 1e-12:
            if not square:
                dropped.append(c.kind.lstrip("p"))
                continue
            if quarter % 2:
                c.kind = {"horizontal": "vertical", "vertical": "horizontal",
                          "phorizontal": "pvertical", "pvertical": "phorizontal"}[c.kind]
        kept.append(c)
    sk.constraints = kept
    return dropped


def _held_points(sk, c) -> set:
    return sk._constraint_points(c)


# -- patterns

def _copy(sk: Sketch, items, pts, place, same=None, circles=None, turn=0.0, flip=False) -> dict:
    """A copy of the items whose points go where `place(point index)` says; points in `same` are
    shared rather than copied. A copied circle keeps the radius of the one before it, which
    `circles` (original -> latest copy) tracks. `flip`: a mirror image, whose arcs run the other way
    round (their ends swap). Returns old point -> new point."""
    same = same or set()
    circles = {} if circles is None else circles
    to = {p: p if p in same else sk.add_point(*place(p)) for p in pts}
    for k, i in sorted(items):
        if k == "l":
            a, b = sk.lines[i]
            j = sk.add_line(to[a], to[b])
            new = ("l", j)
        elif k == "c":
            c, r = sk.circles[i]
            j = sk.add_circle(to[c], r)
            sk.constraints.append(Constraint("equal_radius", [circles.get(i, i), j]))
            circles[i] = j
            new = ("c", j)
        elif k == "a":
            c, a, b = sk.arcs[i]
            new = ("a", sk.add_arc(to[c], to[b], to[a]) if flip else sk.add_arc(to[c], to[a], to[b]))
        elif k == "s":
            new = ("s", sk.add_spline([to[p] for p in sk.splines[i]]))
        elif k == "e":
            e = [to[p] for p in sk.ellipses[i]]
            if flip and len(e) == 5:
                e[3], e[4] = e[4], e[3]
            new = ("e", sk.add_ellipse(*e))
        elif k == "t":
            t = sk.texts[i]
            new = ("t", sk.add_text(to[t["at"]], t["text"], t["size"], (t["angle"] + turn + 180) % 360 - 180,
                                    t["font"], t["style"]))
        else:
            continue
        if sk.is_construction(k, i):
            sk.construction.add(new)
    return to


def linear_pattern(sk: Sketch, items, count: int, spacing: float, direction: float = 0.0) -> int:
    """`count` - 1 copies of the items, each `spacing` further along `direction` (degrees from +u).
    A dashed construction line joins the first point to its first copy and carries the spacing
    dimension (and horizontal or vertical, when the direction is). Returns that dimension's index."""
    count = int(count)
    if not 2 <= count <= MAX_COPIES:
        raise TransformError(f"a pattern has 2 to {MAX_COPIES} copies")
    if spacing <= 0:
        raise TransformError("the spacing must be greater than zero")
    pts = item_points(sk, items)
    if not pts:
        raise TransformError("select sketch items to pattern")
    du, dv = _turn(spacing, 0.0, direction)
    a = pts[0]
    prev = {p: p for p in pts}
    first, circles = None, {}
    for k in range(1, count):
        to = _copy(sk, items, pts, lambda p, k=k: (sk.points[p][0] + k * du, sk.points[p][1] + k * dv),
                   circles=circles)
        if first is None:
            first = to[a]
            axis = sk.add_line(a, first)
            sk.construction.add(("l", axis))
            d = direction % 180
            if abs(d) < 1e-9 or abs(d - 180) < 1e-9:
                sk.constraints.append(Constraint("horizontal", [axis]))
            elif abs(d - 90) < 1e-9:
                sk.constraints.append(Constraint("vertical", [axis]))
            sk.constraints.append(Constraint("distance", [a, first], spacing))
            dim = len(sk.constraints) - 1
        for p in pts:
            if k == 1 and p == a:
                continue  # the first copy of the first point is placed by the dimension
            sk.constraints.append(Constraint("translate", [prev[p], to[p], a, first]))
        prev = to
    sk.version += 1
    return dim


def circular_pattern(sk: Sketch, items, count: int, total: float = 360.0, centre: int | None = None) -> int:
    """`count` copies (the original among them) turned about point `centre` (a new fixed point at
    the origin when None), spread over `total` degrees (a full turn: evenly round). Dashed lines
    from the centre to the first point and its first copy carry the angle between them. Returns
    the index of that angle dimension, or -1 for two copies half a turn apart (no angle to set)."""
    count = int(count)
    if not 2 <= count <= MAX_COPIES:
        raise TransformError(f"a pattern has 2 to {MAX_COPIES} copies")
    if not 0 < abs(total) <= 360:
        raise TransformError("the angle must be between 0° and 360°")
    full = abs(abs(total) - 360) < 1e-9
    step = total / count if full else total / (count - 1)
    if centre is None:
        centre = sk.add_point(0.0, 0.0)
        sk.constraints.append(Constraint("fixed", [centre]))
    pts = [p for p in item_points(sk, items) if p != centre]
    cu, cv = sk.points[centre]
    at_centre = {p for p in pts if math.dist(sk.points[p], (cu, cv)) < 1e-9}
    a = next((p for p in pts if p not in at_centre), None)
    if a is None:
        raise TransformError("select sketch items away from the centre to pattern")
    half = abs(abs(step) - 180) < 1e-9
    if abs(math.sin(math.radians(step))) < 1e-9 and not half:
        raise TransformError("the copies would land on each other")
    prev = {p: p for p in pts}
    dim, first, circles = -1, None, {}

    def place(p, k):
        u, v = _turn(sk.points[p][0] - cu, sk.points[p][1] - cv, k * step)
        return cu + u, cv + v

    for k in range(1, count):
        to = _copy(sk, items, pts, lambda p, k=k: place(p, k), same={centre} | at_centre, circles=circles,
                   turn=k * step)
        if first is None:
            first = to[a]
            if not half:
                la, lb = sk.add_line(centre, a), sk.add_line(centre, first)
                sk.construction |= {("l", la), ("l", lb)}
                sk.constraints.append(Constraint("equal", [la, lb]))
                turn = abs(step) % 360
                sk.constraints.append(Constraint("angle", [la, lb], min(turn, 360 - turn)))
                dim = len(sk.constraints) - 1
        for p in pts:
            if p in at_centre or (k == 1 and p == a and not half):
                continue
            if half:
                sk.constraints.append(Constraint("half_turn", [centre, prev[p], to[p]]))
            else:
                sk.constraints.append(Constraint("rotate", [centre, prev[p], to[p], a, first]))
        prev = to
    sk.version += 1
    return dim


# -- mirroring

def _on_line(sk: Sketch, p: int, axis: int) -> bool:
    a, b = (sk.points[q] for q in sk.lines[axis])
    q = sk.points[p]
    return math.dist(q, reflect_point_across_line(q, a, b)) < 1e-6


def on_mirror_line(sk: Sketch, item, axis: int) -> bool:
    """Is the item its own mirror image: a point or line on the mirror line, or a circle centred on it?"""
    return item[0] in "plc" and all(_on_line(sk, p, axis) for p in item_points(sk, [item]))


def mirror(sk: Sketch, items, axis: int) -> list[Constraint]:
    """Add the items' mirror images across line `axis`, their points held symmetric to the originals.
    Points on the line are shared, so a half outline that ends on it closes. Returns constraints for
    the caller to add one by one where the sketch takes them (a line that is vertical, say, or
    dimensioned is held in part already): the line fixed where it is, and the shared points on it."""
    items = [it for it in items if it != ("l", axis) and not on_mirror_line(sk, it, axis)]
    pts = item_points(sk, items)
    ends = sk.lines[axis]
    a, b = (tuple(sk.points[p]) for p in ends)
    shared = {p for p in pts if _on_line(sk, p, axis)}
    first_spline = len(sk.splines)
    to = _copy(sk, items, pts, lambda p: reflect_point_across_line(sk.points[p], a, b), same=shared, flip=True)
    sk.constraints += [Constraint("symmetry", [p, to[p], axis]) for p in pts if p not in shared]
    # a mirrored spline leaves a mirrored line the same way
    splines = {i: first_spline + n for n, i in enumerate(sorted(i for k, i in items if k == "s"))}
    lines = {i for k, i in items if k == "l"}
    for c in list(sk.constraints):
        if c.kind == "tangent_spline" and c.refs[1] in splines and c.refs[0] in lines:
            image = {to[p] for p in sk.lines[c.refs[0]]}
            twin = next(j for j in range(len(sk.lines) - 1, -1, -1) if set(sk.lines[j]) == image)
            sk.constraints.append(Constraint("tangent_spline", [twin, splines[c.refs[1]]]))
    sk.version += 1
    held = {c.refs[0] for c in sk.constraints if c.kind in ("point_on_line", "midpoint") and c.refs[1] == axis}
    fixed = {c.refs[0] for c in sk.constraints if c.kind == "fixed"}
    return ([Constraint("fixed", [p]) for p in ends if p not in fixed]
            + [Constraint("point_on_line", [p, axis]) for p in sorted(shared - held - set(ends))])
