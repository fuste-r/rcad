"""Sheet metal: a plate of one thickness cut to a sketch's outline (the base flange), with flanges
bent up or down on straight edges of that outline, each round a bend of the same inside radius; and
the flat pattern it is cut from, worked out with the bend allowance and saved as DXF with its bend
lines.

A step's settings (Feature.sheet): {"t": thickness, "r": inside bend radius, "k": K-factor (where the
neutral layer is, from the inside of the bend: 0.44 is usual for steel, 0.5 the middle),
"flanges": [{"at": [u, v] the middle of the outline edge it is on (sketch coordinates; the straight
edge nearest it is used, so it follows the sketch as it changes), "length": the flat part beyond the
bend, "angle": degrees bent (90: square), "up": bent toward the sketch plane's normal (True) or away,
"from" / "to": how far in from the edge's ends it starts and stops (0: the whole edge; a bend relief
is cut into the plate beside an end it stops short of), "more": bends on its far edge (see legs),
"tabs": [{"end": "start" | "end", "leg": which of its flat parts (0: the first), "length", "angle",
"inward": bent in over the plate (True) or out}] flanges off its side edges}], "relief": the corner reliefs, "bend_relief": {"shape": "square" |
"round" | "none", "size": its width (0: the thickness)}}.

The plate sits on the sketch plane and is `t` thick along its normal; a flange's bend starts at the
outline's edge (the outline is the base's size, the flanges are added outside it). Everything here
is in the sketch's own coordinates (the kernel places it on the plane)."""
from __future__ import annotations

import math

import numpy as np
from build123d import Edge, Face, Location, Solid, Vector, Wire, extrude

K_STEEL = 0.44


def new_sheet(t: float = 2.0, r: float | None = None) -> dict:
    return {"t": float(t), "r": float(t if r is None else r), "k": K_STEEL, "flanges": []}


def straight_edges(face: Face) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The outline's straight edges as (start, end, outward normal), in 2D (the sketch's u, v)."""
    out = []
    for e in face.outer_wire().edges():
        if e.geom_type.name != "LINE":
            continue
        p, q = np.array(tuple(e @ 0))[:2], np.array(tuple(e @ 1))[:2]
        d = q - p
        if np.linalg.norm(d) < 1e-9:
            continue
        n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        mid = (p + q) / 2
        probe = Vector(*(mid + n * 1e-3), 0)
        if face.is_inside(probe):
            n = -n
        out.append((p, q, n))
    return out


def edge_for(face: Face, at) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The straight outline edge whose middle is nearest `at` (u, v)."""
    edges = straight_edges(face)
    if not edges:
        raise ValueError("the outline has no straight edge for a flange")
    at = np.asarray(at, float)[:2]
    return min(edges, key=lambda e: float(np.linalg.norm((e[0] + e[1]) / 2 - at)))


def bend_allowance(angle: float, r: float, t: float, k: float) -> float:
    """The flat length a bend takes: along its neutral layer (radius r + k t), over its angle."""
    return math.radians(angle) * (r + k * t)


MORE_KINDS = {"flange": "Flange", "hem": "Hem", "jog": "Jog"}
RELIEFS = [("none", "None"), ("square", "Square"), ("round", "Round")]
BEND_RELIEFS = [("square", "Square"), ("round", "Round"), ("none", "None")]


def legs(fl: dict, r: float, t: float) -> list[tuple[float, int, float, float]]:
    """A flange's bends, each (angle in degrees, way: +1 toward the plate's top face as the sheet is
    then, -1 away, flat length after it, inside radius): its own bend, then whatever is on its far edge
    ("more": flanges on the flange, hems folded back, jogs stepping it over)."""
    way = 1 if fl.get("up", True) else -1
    out = [(float(fl.get("angle", 90.0)), way, float(fl.get("length", 0.0)), float(fl.get("r", r)))]
    for m in fl.get("more", []):
        kind = m.get("kind", "flange")
        way = way if m.get("way", "same") == "same" else -way
        if kind == "hem":  # folded right back, the gap between the two layers its inside diameter
            out.append((180.0, way, float(m.get("length", 0.0)), max(float(m.get("gap", t)), 0.0) / 2))
        elif kind == "jog":  # over and back again: stepped `offset` (on its middle), then on as before
            a = float(m.get("angle", 90.0))
            rr = float(m.get("r", r))
            rise = 2 * (rr + t / 2) * (1 - math.cos(math.radians(a)))
            middle = (float(m.get("offset", 2 * t)) - rise) / max(math.sin(math.radians(a)), 1e-9)
            if middle < -1e-9:
                raise ValueError(f"a jog of {float(m.get('offset', 2 * t)):g} is too small for its bends "
                                 f"(at least {rise:.3g} at {a:g}°)")
            out.append((a, way, max(middle, 0.0), rr))
            out.append((a, -way, float(m.get("length", 0.0)), rr))
        else:
            out.append((float(m.get("angle", 90.0)), way, float(m.get("length", 0.0)), float(m.get("r", r))))
    return out


def check(sheet: dict) -> None:
    t, r, k = float(sheet.get("t", 0)), float(sheet.get("r", 0)), float(sheet.get("k", K_STEEL))
    if t <= 0:
        raise ValueError("the thickness must be above 0")
    if r < 0:
        raise ValueError("the bend radius can't be below 0")
    if not 0 <= k <= 1:
        raise ValueError("the K-factor is between 0 (the inside of the bend) and 1 (the outside)")
    relief = sheet.get("relief") or {}
    if relief.get("shape", "none") not in dict(RELIEFS) or float(relief.get("size", 0.0)) < 0:
        raise ValueError("a corner relief is none, square or round, and its size 0 (as the bend) or more")
    bend = sheet.get("bend_relief") or {}
    if bend.get("shape", "square") not in dict(BEND_RELIEFS) or float(bend.get("size", 0.0)) < 0:
        raise ValueError("a bend relief is square, round or none, and its width 0 (the thickness) or more")
    for fl in sheet.get("flanges", []):
        if float(fl.get("from", 0.0)) < 0 or float(fl.get("to", 0.0)) < 0:
            raise ValueError("a flange's insets can't be below 0")
        for tab in fl.get("tabs", []):
            if tab.get("end") not in ("start", "end"):
                raise ValueError("a tab is on a flange's start or end")
            ls = legs(fl, r, t)
            j = int(tab.get("leg", 0))
            if not 0 <= j < len(ls) or ls[j][2] <= 1e-9:
                raise ValueError("a tab goes on one of a flange's flat parts")
            for angle, _way, length, rr in legs(tab, r, t):
                if not 0 < angle <= 180 or length < 0:
                    raise ValueError("a tab bends between 0° and 180°, its length 0 or more")
        for angle, _way, length, rr in legs(fl, r, t):
            if not 0 < angle <= 180:
                raise ValueError("a flange bends between 0° and 180°")
            if length < 0:
                raise ValueError("a flange's length can't be below 0")
            if rr < 0:
                raise ValueError("a bend radius can't be below 0")
            if angle >= 180 - 1e-9 and rr <= 1e-9:
                raise ValueError("a bend right back (a hem) needs a gap above 0 between its layers")


def _rot(v, a: float) -> np.ndarray:
    c, s_ = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


def _left(d) -> np.ndarray:
    return np.array([-d[1], d[0]])


def section_path(fl: dict, r: float, t: float):
    """A flange's middle surface across its edge, in (out from the edge, up from the plate's bottom):
    ([("arc", centre, start point, angle (signed, radians)) | ("line", from, to)], each bend's (start,
    end) distance unrolled along it)."""
    m, d = np.array([0.0, t / 2]), np.array([1.0, 0.0])
    parts, bends, along = [], [], 0.0
    for angle, way, length, rr in legs(fl, r, t):
        a = math.radians(angle) * way
        rm = rr + t / 2
        c = m + way * rm * _left(d)
        parts.append(("arc", c, m.copy(), a))
        m = c + _rot(m - c, a)
        d = _rot(d, a)
        bends.append((along, along + abs(a) * rm, way, angle, rr))  # (the middle's length; the flat uses the K-factor)
        along += abs(a) * rm
        if length > 1e-9:
            parts.append(("line", m.copy(), m + d * length))
            m = m + d * length
            along += length
    return parts, bends


def _section(n2, fl: dict, r: float, t: float):
    """A flange's cross-section as a closed wire, its edge at the origin: n2 outward in the plane, z
    the plate's normal (the bottom face at z = 0, the top at z = t)."""
    n = np.array([n2[0], n2[1], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    to3 = lambda p: Vector(*(p[0] * n + p[1] * z))
    parts, _bends = section_path(fl, r, t)
    edges = []
    for part in parts:
        if part[0] == "arc":  # the bend's inside and outside, round its axis
            _, c, m0, a = part
            dirs = [_rot(m0 - c, a * f) for f in (0.0, 0.5, 1.0)]
            rm = float(np.linalg.norm(m0 - c))
            for side in (1.0, -1.0):
                rho = rm + side * t / 2
                if rho <= 1e-9:
                    continue  # (a sharp inside corner: no arc)
                q = [c + dv / rm * rho for dv in dirs]
                edges.append(Edge.make_three_point_arc(to3(q[0]), to3(q[1]), to3(q[2])))
        else:  # a flat part's two faces
            _, p0, p1 = part
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            for side in (1.0, -1.0):
                off = _left(d) * side * t / 2
                edges.append(Edge.make_line(to3(p0 + off), to3(p1 + off)))
    # the far end and the end against the plate: across the thickness
    end_m, end_d = _path_end(parts)
    edges.append(Edge.make_line(to3(end_m + _left(end_d) * t / 2), to3(end_m - _left(end_d) * t / 2)))
    edges.append(Edge.make_line(to3(np.array([0.0, t])), to3(np.array([0.0, 0.0]))))
    return Wire.combine(edges)[0]


def _path_end(parts) -> tuple[np.ndarray, np.ndarray]:
    """Where the middle surface ends, and its way there."""
    kind = parts[-1][0]
    if kind == "line":
        p0, p1 = parts[-1][1], parts[-1][2]
        return p1, (p1 - p0) / np.linalg.norm(p1 - p0)
    _, c, m0, a = parts[-1]
    end = c + _rot(m0 - c, a)
    return end, _left(end - c) / np.linalg.norm(end - c) * np.sign(a)


def flange_solid(p, q, n2, fl: dict, t: float, r: float) -> Solid:
    """A flange on the outline edge p → q (2D, outward normal n2), in the sketch's coordinates."""
    d = np.asarray(q, float) - np.asarray(p, float)
    length = float(np.linalg.norm(d))
    wire = _section(n2, fl, r, t)
    face = Face(wire).translate(Vector(float(p[0]), float(p[1]), 0.0))
    return extrude(face, amount=length, dir=Vector(*(d / length), 0.0))


def _flanged(face: Face, sheet: dict) -> list[dict]:
    """Each flange with its outline edge: {"fl", "p", "q", "n"}; two on one edge is an error."""
    out, used = [], set()
    for fl in sheet.get("flanges", []):
        p, q, n = edge_for(face, fl["at"])
        key = (tuple(np.round(p, 6)), tuple(np.round(q, 6)))
        if key in used:
            raise ValueError("two flanges on the same edge")
        used.add(key)
        out.append({"fl": fl, "p": p, "q": q, "n": n})
    return out


def relief_size(sheet: dict) -> float:
    relief = sheet.get("relief") or {}
    size = float(relief.get("size", 0.0))
    return size if size > 1e-9 else float(sheet["r"]) + float(sheet["t"])


def _reliefs(face: Face, sheet: dict, items: list[dict]) -> tuple[Face, list[dict]]:
    """Corner reliefs: where two flanged edges meet, a square or round cut at the corner, and both
    flanges stopping short of it. (The outline with its cuts, the flanges with their ends.)"""
    shape = (sheet.get("relief") or {}).get("shape", "none")
    for it in items:
        it["a"], it["b"] = it["p"], it["q"]
    if shape == "none" or len(items) < 2:
        return _insets(face, sheet, items)
    rho = relief_size(sheet)
    ends: dict[tuple, list[tuple[dict, str]]] = {}
    for it in items:
        for end in ("p", "q"):
            ends.setdefault(tuple(np.round(it[end], 6)), []).append((it, end))
    cuts = []
    for corner, meeting in ends.items():
        if len(meeting) < 2:
            continue
        v = np.asarray(corner, float)
        ways = []
        for it, end in meeting:
            other = it["q"] if end == "p" else it["p"]
            along = (other - v) / np.linalg.norm(other - v)
            if rho >= np.linalg.norm(other - v) / 2 - 1e-9:
                raise ValueError(f"a corner relief of {rho:.3g} is too big for an edge {np.linalg.norm(other - v):.3g} long")
            it["a" if end == "p" else "b"] = v + along * rho
            ways.append(along)
        if shape == "round":
            cuts.append(Face(Wire.make_circle(rho).moved(Location(Vector(v[0], v[1], 0)))))
        else:
            a, b = ways[0], ways[1]
            corners = [v, v + a * rho, v + (a + b) * rho, v + b * rho]
            area = sum(c0[0] * c1[1] - c1[0] * c0[1] for c0, c1 in zip(corners, corners[1:] + corners[:1]))
            if area < 0:
                corners.reverse()
            cuts.append(Face(Wire.make_polygon([Vector(c[0], c[1], 0) for c in corners], close=True)))
    for c in cuts:
        face = face.cut(c).clean()
    faces = face.faces() if hasattr(face, "faces") else [face]
    if len(faces) != 1:
        raise ValueError("the corner reliefs cut the plate apart")
    return _insets(faces[0], sheet, items)


def _poly(pts) -> Face:
    """A face from 2D corners, counter-clockwise."""
    pts = [np.asarray(c, float) for c in pts]
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
    if area < 0:
        pts = pts[::-1]
    return Face(Wire.make_polygon([Vector(float(c[0]), float(c[1]), 0) for c in pts], close=True))


def _insets(face: Face, sheet: dict, items: list[dict]) -> tuple[Face, list[dict]]:
    """Flanges on part of their edge: their ends moved in ("from", "to"), and beside an end that stops
    short of the edge's, a bend relief cut into the plate (as wide as the thickness unless given, as deep
    as the bend: r + t), so the bend can't tear the plate there."""
    t, r = float(sheet["t"]), float(sheet["r"])
    bend = sheet.get("bend_relief") or {}
    shape = bend.get("shape", "square")
    width = float(bend.get("size", 0.0)) or t
    depth = r + t
    cuts = []
    for it in items:
        fl = it["fl"]
        e = (it["q"] - it["p"]) / np.linalg.norm(it["q"] - it["p"])
        start, stop = float(fl.get("from", 0.0)), float(fl.get("to", 0.0))
        if start <= 1e-9 and stop <= 1e-9:
            continue
        a = it["p"] + e * start
        b = it["q"] - e * stop
        if float((a - it["a"]) @ e) > 0:
            it["a"] = a
        if float((it["b"] - b) @ e) > 0:
            it["b"] = b
        if float((it["b"] - it["a"]) @ e) < 1e-6:
            raise ValueError("a flange's insets leave none of its edge")
        for end, inset, out in ((it["a"], start, -e), (it["b"], stop, e)):
            if inset <= 1e-9 or shape == "none":
                continue
            # the slot: from the flange's end outward along the edge, into the plate (against n)
            deep = depth - width / 2 if shape == "round" else depth
            cuts.append(_poly([end, end + out * width, end + out * width - it["n"] * deep, end - it["n"] * deep]))
            if shape == "round":
                c = end + out * width / 2 - it["n"] * deep
                cuts.append(Face(Wire.make_circle(width / 2).moved(Location(Vector(c[0], c[1], 0)))))
    for c in cuts:
        face = face.cut(c).clean()
    faces = face.faces() if hasattr(face, "faces") else [face]
    if len(faces) != 1:
        raise ValueError("the bend reliefs cut the plate apart")
    return faces[0], items


def _leg_line(fl: dict, j: int, r: float, t: float):
    """Flat part j of a flange (its index in legs) in its section: (start, end) of its middle line."""
    parts, _b = section_path(fl, r, t)
    lines = [p for p in parts if p[0] == "line"]
    k = sum(1 for leg in legs(fl, r, t)[:j] if leg[2] > 1e-9)
    return lines[k][1], lines[k][2]


def _tab(fl: dict, tab: dict, r: float, t: float) -> dict:
    """A tab as a flange of its own: "up" (toward its flat part's top face) from "inward" (in over the
    plate, as the flat part leans)."""
    p0, p1 = _leg_line(fl, int(tab.get("leg", 0)), r, t)
    up_out = _left((p1 - p0) / np.linalg.norm(p1 - p0))[0]  # (the top face's way, out from the edge)
    inward = bool(tab.get("inward", True))
    up = inward if up_out < -1e-9 else (not inward) if up_out > 1e-9 else inward
    return {**tab, "up": up}


def tab_solid(it: dict, tab: dict, t: float, r: float) -> Solid:
    """A tab: a flange off the side edge (at the flange's start or end) of one of its flat parts."""
    from build123d import Plane
    fl = it["fl"]
    a, b, n2 = it["a"], it["b"], it["n"]
    e2 = (b - a) / np.linalg.norm(b - a)
    p0, p1 = _leg_line(fl, int(tab.get("leg", 0)), r, t)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    up = _left(d)
    n3, z3, e3 = np.array([n2[0], n2[1], 0.0]), np.array([0.0, 0.0, 1.0]), np.array([e2[0], e2[1], 0.0])
    to3 = lambda q, w: np.array([w[0], w[1], 0.0]) + q[0] * n3 + q[1] * z3
    at = a if tab["end"] == "start" else b
    x3 = -e3 if tab["end"] == "start" else e3
    y3 = d[0] * n3 + d[1] * z3
    zz = up[0] * n3 + up[1] * z3
    origin = to3(p0 - up * t / 2, at)
    length = float(np.linalg.norm(p1 - p0))
    if float(np.cross(x3, y3) @ zz) < 0:  # (the edge runs the other way: from the leg's far end)
        origin, y3 = to3(p1 - up * t / 2, at), -y3
    local = flange_solid((0.0, 0.0), (0.0, length), (1.0, 0.0), _tab(fl, tab, r, t), t, r)
    plane = Plane(origin=tuple(map(float, origin)), x_dir=tuple(map(float, x3)), z_dir=tuple(map(float, zz)))
    return plane.from_local_coords(local)


def build(face: Face, sheet: dict) -> Solid:
    """The part: the outline as a plate `t` thick with its flanges (one solid)."""
    check(sheet)
    t, r = float(sheet["t"]), float(sheet["r"])
    face, items = _reliefs(face, sheet, _flanged(face, sheet))
    solid = extrude(face, amount=t)
    for it in items:
        solid = solid.fuse(flange_solid(it["a"], it["b"], it["n"], it["fl"], t, r)).clean()
        for tab in it["fl"].get("tabs", []):
            solid = solid.fuse(tab_solid(it, tab, t, r)).clean()
    solids = solid.solids()
    if len(solids) != 1:
        raise ValueError("the flanges don't join the plate")
    return solids[0]


def flat_pattern(face: Face, sheet: dict) -> dict:
    """The blank it is bent from, flat: {"outline": [closed (N, 2) polylines], "bends": [(a, b, up,
    angle)], "size": (width, height)} in the sketch's coordinates. Each flange unrolls straight out
    from its edge: each bend's allowance, then its flat length, and so on along it."""
    check(sheet)
    t, r, k = float(sheet["t"]), float(sheet["r"]), float(sheet.get("k", K_STEEL))
    blank, items = _reliefs(face, sheet, _flanged(face, sheet))
    bends = []
    for it in items:
        p, q, n, fl = it["a"], it["b"], it["n"], it["fl"]
        out = 0.0
        for angle, way, length, rr in legs(fl, r, t):
            ba = bend_allowance(angle, rr, t, k)
            for s_ in (out, out + ba):  # where the bend starts and ends, flat
                bends.append((p + n * s_, q + n * s_, way > 0, angle))
            out += ba + length
        corners = [p, q, q + n * out, p + n * out]
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1]))
        if area < 0:  # (counter-clockwise, facing the same way as the outline, so they merge into one)
            corners.reverse()
        strip = Face(Wire.make_polygon([Vector(c[0], c[1], 0) for c in corners], close=True))
        blank = blank.fuse(strip).clean()
        e = (q - p) / np.linalg.norm(q - p)
        steps = legs(fl, r, t)
        for tab in fl.get("tabs", []):  # off the strip's end, beside the flat part it is on
            j = int(tab.get("leg", 0))
            u0 = sum(bend_allowance(ang, rr, t, k) + ln for ang, _w, ln, rr in steps[:j])
            u0 += bend_allowance(steps[j][0], steps[j][3], t, k)
            u1 = u0 + steps[j][2]
            at, out_e = (p, -e) if tab["end"] == "start" else (q, e)
            reach = 0.0
            for angle, way, length, rr in legs(_tab(fl, tab, r, t), r, t):
                ba = bend_allowance(angle, rr, t, k)
                for s_ in (reach, reach + ba):
                    bends.append((at + out_e * s_ + n * u0, at + out_e * s_ + n * u1, way > 0, angle))
                reach += ba + length
            blank = blank.fuse(_poly([at + n * u0, at + n * u1, at + n * u1 + out_e * reach,
                                      at + n * u0 + out_e * reach])).clean()
    faces = blank.faces() if hasattr(blank, "faces") else [blank]
    outline = []
    for f in faces:
        for w in [f.outer_wire()] + list(f.inner_wires()):
            outline.append(_polyline(w))
    allp = np.concatenate(outline) if outline else np.zeros((0, 2))
    size = tuple(allp.max(0) - allp.min(0)) if len(allp) else (0.0, 0.0)
    return {"outline": outline, "bends": bends, "size": size}


def _polyline(w: Wire) -> np.ndarray:
    """A closed wire as points in order round it (curves in short pieces), not repeating the first.
    Each edge is taken whichever way round joins it to the one before."""
    pieces = []
    for e in w.edges():
        n = 1 if e.geom_type.name == "LINE" else 24
        pieces.append(np.array([tuple(e @ (j / n))[:2] for j in range(n + 1)], float))
    if not pieces:
        return np.zeros((0, 2))
    pts = list(pieces[0])
    if len(pieces) > 1 and min(np.linalg.norm(pieces[0][0] - pieces[1][[0, -1]], axis=1)) < \
            min(np.linalg.norm(pieces[0][-1] - pieces[1][[0, -1]], axis=1)):
        pts.reverse()  # (the first edge runs the other way)
    for piece in pieces[1:]:
        if np.linalg.norm(piece[-1] - pts[-1]) < np.linalg.norm(piece[0] - pts[-1]):
            piece = piece[::-1]
        pts.extend(piece[1:])
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts.pop()
    return np.array(pts, float)


def write_dxf(path: str, flat: dict, units: str = "mm") -> None:
    """The flat pattern as DXF: its outline on layer CUT, the bend lines dashed on layer BEND (with
    the way and angle of each bend as text beside it, on layer NOTES)."""
    import ezdxf
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.IN if units == "in" else ezdxf.units.MM
    k = 1 / 25.4 if units == "in" else 1.0
    doc.layers.add("CUT", color=7)
    doc.layers.add("BEND", color=1, linetype="DASHED")
    doc.layers.add("NOTES", color=3)
    msp = doc.modelspace()
    for poly in flat["outline"]:
        msp.add_lwpolyline([tuple(p * k) for p in poly], close=True, dxfattribs={"layer": "CUT"})
    for j, (a, b, up, angle) in enumerate(flat["bends"]):
        msp.add_line(tuple(np.asarray(a) * k), tuple(np.asarray(b) * k), dxfattribs={"layer": "BEND"})
        if j % 2 == 1:  # (one note a bend, between its two lines)
            mid = (np.asarray(a) + np.asarray(b)) / 2 * k
            msp.add_text(f"{'UP' if up else 'DOWN'} {angle:g}°", height=2.5 * k,
                         dxfattribs={"layer": "NOTES", "insert": tuple(mid)})
    doc.saveas(path)
