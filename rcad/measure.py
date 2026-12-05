"""Measurements of what is selected on the model: lengths, diameters, areas, volumes, sizes, the
distance and angle between two faces or edges. Read straight from the B-rep (exact, not the mesh)."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRepExtrema import BRepExtrema_DistShapeShape

from . import refs
from .units import MM, Unit

PARALLEL = 1e-6  # |sin| below this: two directions are parallel


def _sq(unit: Unit, mm2: float) -> str:
    return f"{round(mm2 / unit.mm ** 2, unit.decimals):g} {unit.name}²"


def _cube(unit: Unit, mm3: float) -> str:
    return f"{round(mm3 / unit.mm ** 3, unit.decimals):g} {unit.name}³"


def _angle(a, b) -> float:
    """The angle (degrees, 0 to 90) between two lines or two planes with these directions/normals."""
    c = min(1.0, abs(float(np.dot(a, b))))
    return math.degrees(math.acos(c))


def distance(a, b) -> float:
    """The shortest distance between two shapes (0 if they touch)."""
    d = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped)
    d.Perform()
    return float(d.Value()) if d.IsDone() else float("nan")


def _flat(face):
    if face.geom_type.name != "PLANE":
        return None
    return refs._vec(face.center()), refs._vec(face.normal_at())


def one(shape, unit: Unit = MM) -> list[str]:
    """What there is to know about one face or edge."""
    if shape.__class__.__name__ == "Edge":
        circle = refs._circle(shape)
        if circle is not None:
            full = abs(float(shape.length) - 2 * math.pi * circle[2]) < 1e-6 * max(1.0, circle[2])
            out = [f"Ø {unit.fmt(2 * circle[2])}"]
            if not full:
                out.append(f"arc {unit.fmt(float(shape.length))}")
            return out
        return [f"Length {unit.fmt(float(shape.length))}"]
    out = []
    if shape.geom_type.name in ("CYLINDER", "CONE"):
        rims = [c for c in (refs._circle(e) for e in shape.edges()) if c is not None]
        if rims and shape.geom_type.name == "CYLINDER":
            out.append(f"Ø {unit.fmt(2 * rims[0][2])}")
    out.append(f"Area {_sq(unit, float(shape.area))}")
    return out


def pair(a, b, unit: Unit = MM) -> list[str]:
    """Distance (and angle) between two faces or edges."""
    out = []
    ca, cb = (refs._circle(s) if s.__class__.__name__ == "Edge" else None for s in (a, b))
    if ca is not None and cb is not None:  # two round edges: the distance between their centres
        out.append(f"Centres {unit.fmt(float(np.linalg.norm(ca[0] - cb[0])))} apart")
    fa, fb = (_flat(s) if s.__class__.__name__ == "Face" else None for s in (a, b))
    la, lb = (refs._line_dir(s) if s.__class__.__name__ == "Edge" else None for s in (a, b))
    if fa is not None and fb is not None:
        if _angle(fa[1], fb[1]) < math.degrees(PARALLEL):  # parallel faces: the gap between their planes
            out.append(f"Gap {unit.fmt(abs(float(np.dot(fa[1], fb[0] - fa[0]))))}")
        else:
            out.append(f"Angle {_angle(fa[1], fb[1]):.4g}°")
    elif la is not None and lb is not None:
        ang = _angle(la, lb)
        if ang < math.degrees(PARALLEL):
            off = refs._vec(b @ 0) - refs._vec(a @ 0)
            gap = float(np.linalg.norm(off - np.dot(off, la) * la))
            out.append(f"Gap {unit.fmt(gap)}")
        else:
            out.append(f"Angle {ang:.4g}°")
    elif (fa is not None and lb is not None) or (fb is not None and la is not None):
        n, d = (fa[1], lb) if fa is not None else (fb[1], la)
        out.append(f"Angle {90 - _angle(n, d):.4g}°")  # between the edge and the face
    if not any(s.startswith("Gap") for s in out):  # parallel: the gap says it; else the nearest points
        at = 1 if out and out[0].startswith("Centres") else 0
        out.insert(at, f"Distance {unit.fmt(distance(a, b))}")
    return out


def bodies(solids: list, unit: Unit = MM, densities: list | None = None) -> list[str]:
    """Volume, area and overall size of some bodies (and their mass, given their densities in g/cm³)."""
    vol = sum(float(s.volume) for s in solids)
    area = sum(float(s.area) for s in solids)
    lo = np.min([refs._vec(s.bounding_box().min) for s in solids], axis=0)
    hi = np.max([refs._vec(s.bounding_box().max) for s in solids], axis=0)
    size = " × ".join(f"{round(v / unit.mm, unit.decimals):g}" for v in hi - lo)
    out = [f"Volume {_cube(unit, vol)}", f"Area {_sq(unit, area)}", f"Size {size} {unit.name}"]
    if densities is not None:
        from .mass import fmt_mass
        out.insert(1, f"Mass {fmt_mass(sum(float(s.volume) * d / 1000 for s, d in zip(solids, densities)), unit)}")
    return out


def _num(unit: Unit, mm: float) -> str:
    return f"{round(mm / unit.mm, unit.decimals):g}"


def points(vs: list, others: list, unit: Unit = MM) -> list[str]:
    """One corner: where it is. Two: the distance and its X, Y, Z parts. A corner and a face or
    edge: the distance between them."""
    ps = [refs._vec(v) for v in vs]
    if len(ps) == 1 and not others:
        x, y, z = (_num(unit, c) for c in ps[0])
        return [f"X {x} · Y {y} · Z {z} {unit.name}"]
    if len(ps) == 2 and not others:
        d = ps[1] - ps[0]
        parts = " ".join(f"Δ{k} {_num(unit, abs(c))}" for k, c in zip("XYZ", d))
        return [f"Distance {unit.fmt(float(np.linalg.norm(d)))}", f"{parts} {unit.name}"]
    if len(ps) == 1 and len(others) == 1:
        return [f"Distance {unit.fmt(distance(vs[0], others[0]))}"]
    return []


def selection(faces: list, edges: list, solids: list | None, unit: Unit = MM, vertices: list = ()) -> list[str]:
    """Measurements for a selection of B-rep faces, edges and vertices (or whole bodies), or []."""
    if solids:
        return bodies(solids, unit)
    if vertices:
        return points(list(vertices), list(faces) + list(edges), unit)
    shapes = list(faces) + list(edges)
    if len(shapes) == 1:
        return one(shapes[0], unit)
    if len(shapes) == 2:
        return pair(shapes[0], shapes[1], unit)
    if faces and not edges:
        return [f"Area {_sq(unit, sum(float(f.area) for f in faces))}"]
    if edges and not faces:
        return [f"Length {unit.fmt(sum(float(e.length) for e in edges))}"]
    return []
