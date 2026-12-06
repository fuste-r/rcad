"""Sheet metal: a plate of one thickness cut to a sketch's outline (the base flange), with flanges
bent up or down on straight edges of that outline, each round a bend of the same inside radius; and
the flat pattern it is cut from, worked out with the bend allowance and saved as DXF with its bend
lines.

A step's settings (Feature.sheet): {"t": thickness, "r": inside bend radius, "k": K-factor (where the
neutral layer is, from the inside of the bend: 0.44 is usual for steel, 0.5 the middle),
"flanges": [{"at": [u, v] the middle of the outline edge it is on (sketch coordinates; the straight
edge nearest it is used, so it follows the sketch as it changes), "length": the flat part beyond the
bend, "angle": degrees bent (90: square), "up": bent toward the sketch plane's normal (True) or away}]}.

The plate sits on the sketch plane and is `t` thick along its normal; a flange's bend starts at the
outline's edge (the outline is the base's size, the flanges are added outside it). Everything here
is in the sketch's own coordinates (the kernel places it on the plane)."""
from __future__ import annotations

import math

import numpy as np
from build123d import Edge, Face, Solid, Vector, Wire, extrude

K_STEEL = 0.44


def new_sheet(t: float = 2.0, r: float | None = None) -> dict:
    return {"t": float(t), "r": float(t if r is None else r), "k": K_STEEL, "flanges": []}


def check(sheet: dict) -> None:
    t, r, k = float(sheet.get("t", 0)), float(sheet.get("r", 0)), float(sheet.get("k", K_STEEL))
    if t <= 0:
        raise ValueError("the thickness must be above 0")
    if r < 0:
        raise ValueError("the bend radius can't be below 0")
    if not 0 <= k <= 1:
        raise ValueError("the K-factor is between 0 (the inside of the bend) and 1 (the outside)")
    for fl in sheet.get("flanges", []):
        if not 0 < float(fl.get("angle", 90)) <= 180:
            raise ValueError("a flange bends between 0° and 180°")
        if float(fl.get("length", 0)) < 0:
            raise ValueError("a flange's length can't be below 0")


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


def _section(n2, up: bool, angle: float, r: float, t: float, length: float):
    """A flange's cross-section, as a closed wire across its edge at the origin: the bend round an
    axis r beyond the plate's surface, then the flat part. In 3D: n2 outward in the plane, z its normal."""
    n = np.array([n2[0], n2[1], 0.0])
    z = np.array([0.0, 0.0, 1.0 if up else -1.0])
    surface = t if up else 0.0  # (the inside of the bend is the side it bends toward)
    centre = z * r + np.array([0.0, 0.0, surface])
    a = math.radians(angle)

    def at(rho, alpha):  # alpha 0: straight down from the centre (on the plate's surface), turning out
        return centre + rho * (math.sin(alpha) * n - math.cos(alpha) * z)

    along = math.cos(a) * n + math.sin(a) * z  # (the flat part's way out of the bend)
    i0, i1, o0, o1 = at(r, 0), at(r, a), at(r + t, 0), at(r + t, a)
    v = lambda p: Vector(*p)
    edges = []
    if r > 1e-9:
        edges.append(Edge.make_three_point_arc(v(i0), v(at(r, a / 2)), v(i1)))
    edges.append(Edge.make_three_point_arc(v(o0), v(at(r + t, a / 2)), v(o1)))
    if length > 1e-9:
        i2, o2 = i1 + along * length, o1 + along * length
        edges += [Edge.make_line(v(i1), v(i2)), Edge.make_line(v(i2), v(o2)), Edge.make_line(v(o2), v(o1))]
    else:
        edges.append(Edge.make_line(v(i1), v(o1)))
    edges.append(Edge.make_line(v(o0), v(i0)))  # (against the plate's edge)
    return Wire.combine(edges)[0]


def flange_solid(p, q, n2, fl: dict, t: float, r: float) -> Solid:
    """A flange on the outline edge p → q (2D, outward normal n2), in the sketch's coordinates."""
    d = np.asarray(q, float) - np.asarray(p, float)
    length = float(np.linalg.norm(d))
    wire = _section(n2, bool(fl.get("up", True)), float(fl.get("angle", 90.0)), r, t, float(fl.get("length", 0.0)))
    face = Face(wire).translate(Vector(float(p[0]), float(p[1]), 0.0))
    return extrude(face, amount=length, dir=Vector(*(d / length), 0.0))


def build(face: Face, sheet: dict) -> Solid:
    """The part: the outline as a plate `t` thick with its flanges (one solid)."""
    check(sheet)
    t, r = float(sheet["t"]), float(sheet["r"])
    solid = extrude(face, amount=t)
    used = set()
    for fl in sheet.get("flanges", []):
        p, q, n = edge_for(face, fl["at"])
        key = (tuple(np.round(p, 6)), tuple(np.round(q, 6)))
        if key in used:
            raise ValueError("two flanges on the same edge")
        used.add(key)
        solid = solid.fuse(flange_solid(p, q, n, fl, t, r)).clean()
    solids = solid.solids()
    if len(solids) != 1:
        raise ValueError("the flanges don't join the plate")
    return solids[0]


def flat_pattern(face: Face, sheet: dict) -> dict:
    """The blank it is bent from, flat: {"outline": [closed (N, 2) polylines], "bends": [(a, b, up,
    angle)], "size": (width, height)} in the sketch's coordinates. Each flange unrolls straight out
    from its edge: the bend allowance, then its flat length."""
    check(sheet)
    t, r, k = float(sheet["t"]), float(sheet["r"]), float(sheet.get("k", K_STEEL))
    blank = face
    bends = []
    for fl in sheet.get("flanges", []):
        p, q, n = edge_for(face, fl["at"])
        ba = bend_allowance(float(fl.get("angle", 90.0)), r, t, k)
        out = ba + float(fl.get("length", 0.0))
        corners = [p, q, q + n * out, p + n * out]
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1]))
        if area < 0:  # (counter-clockwise, facing the same way as the outline, so they merge into one)
            corners.reverse()
        strip = Face(Wire.make_polygon([Vector(c[0], c[1], 0) for c in corners], close=True))
        blank = blank.fuse(strip).clean()
        for s in (0.0, ba):  # where the bend starts and ends, flat
            bends.append((p + n * s, q + n * s, bool(fl.get("up", True)), float(fl.get("angle", 90.0))))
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
