"""Sketches as DXF, for laser cutters, CNC routers and other CAD programs: lines, circles and arcs as
true DXF entities (not chopped into polylines), in the sketch's own 2D coordinates, in millimetres.
Construction geometry goes on its own dashed layer, so it is easy to hide or delete."""
from __future__ import annotations

import math
import os

from .sketch import Sketch

LAYER = "Sketch"
CONSTRUCTION = "Construction"


def write(sk: Sketch, path: str) -> dict:
    """Write the sketch to path; returns how many of each were written {"lines", "circles", "arcs", "splines"}."""
    import ezdxf
    from ezdxf import units
    doc = ezdxf.new("R2010", setup=True)  # setup: the standard line types (DASHED)
    doc.units = units.MM
    doc.header["$MEASUREMENT"] = 1  # metric
    doc.layers.add(LAYER, color=7)
    doc.layers.add(CONSTRUCTION, color=8, linetype="DASHED")
    msp = doc.modelspace()
    p = sk.points
    counts = {"lines": 0, "circles": 0, "arcs": 0, "splines": 0, "ellipses": 0, "texts": 0}

    def layer(kind, i):
        return {"layer": CONSTRUCTION if sk.is_construction(kind, i) else LAYER}

    for i, (a, b) in enumerate(sk.lines):
        msp.add_line(tuple(p[a]), tuple(p[b]), dxfattribs=layer("l", i))
        counts["lines"] += 1
    for i, (c, r) in enumerate(sk.circles):
        msp.add_circle(tuple(p[c]), float(r), dxfattribs=layer("c", i))
        counts["circles"] += 1
    for i in range(len(sk.arcs)):
        (cu, cv), r, a0, sweep = sk.arc_geometry(i)
        if sweep >= 2 * math.pi - 1e-12:  # a full turn is a circle
            msp.add_circle((cu, cv), r, dxfattribs=layer("a", i))
        else:  # counter-clockwise from start to end, as in the sketch
            msp.add_arc((cu, cv), r, math.degrees(a0), math.degrees(a0 + sweep), dxfattribs=layer("a", i))
        counts["arcs"] += 1
    for i, pts in enumerate(sk.splines):  # through its points (a closed one ends where it starts)
        sp = msp.add_spline(fit_points=[tuple(p[q]) for q in pts], dxfattribs=layer("s", i))
        t0, t1 = sk.spline_tangents(i)
        if t0 is not None:
            sp.dxf.start_tangent = (*t0, 0)
        if t1 is not None:
            sp.dxf.end_tangent = (*t1, 0)
        counts["splines"] += 1
    for i in range(len(sk.ellipses)):  # centre, major axis (as a vector from it) and the minor/major ratio
        (cu, cv), ra, rb, ang = sk.ellipse_geometry(i)
        if min(ra, rb) < 1e-9:
            continue
        t0, t1 = sk.ellipse_sweep(i)  # (0 to 2π round a whole one)
        if rb > ra:
            ra, rb, ang = rb, ra, ang + math.pi / 2
            t0, t1 = t0 - math.pi / 2, t1 - math.pi / 2  # its angles from the other axis
        msp.add_ellipse((cu, cv), (ra * math.cos(ang), ra * math.sin(ang)), rb / ra, start_param=t0, end_param=t1,
                        dxfattribs=layer("e", i))
        counts["ellipses"] += 1
    for i in range(len(sk.texts)):  # letters as their outlines (no font needed at the other end)
        for poly in sk.text_polylines(i):
            msp.add_lwpolyline(poly, dxfattribs=layer("t", i))
        counts["texts"] += 1
    tmp = path + ".tmp"
    doc.saveas(tmp)
    os.replace(tmp, path)  # never a half-written file
    return counts
