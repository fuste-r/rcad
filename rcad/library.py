"""Standard parts: ISO screws (hex head, socket head, set screws, shoulder screws), nuts, washers,
dowel pins and ball bearings, made to their standard sizes and put in as components (Create → Standard
part…). Put into a selected hole, the size that fits it is picked (`fits_hole`).

Each is made along its own Z axis, the way it goes into a hole: what goes into the hole (a screw's
shank, a pin's lower half, a bearing) is below z = 0 and what stays outside (a screw's head, a nut, a
washer) above it. Put on a hole, z = 0 goes on the hole's rim and -Z down the hole.

A part's settings ("kind", "size", "length", and where it was put: "at", "dir") are kept with the
component, so changing its size or length makes it again in the same place. With "threads" a screw's
shank and a nut's hole have their thread cut (as the Thread tool cuts it): slower to make, so off
unless asked for. Screws, nuts and washers come in ISO metric coarse and fine (M8x1) and in inch
sizes (UNC screws, hex nuts, SAE washers); dowel pins and bearings in metric and inch (R-series); a
part's sizes are kept in mm either way."""
from __future__ import annotations

import numpy as np

from . import imports, threads

# ISO 4017 hex head screws and ISO 4032 nuts: across flats s, head height k, nut height m;
# ISO 4762 socket head cap screws: head Ø dk, key size; ISO 7089 washers: hole d1, outside d2, h
METRIC = {
    "M2": {"d": 2.0, "s": 4.0, "k": 1.4, "m": 1.6, "dk": 3.8, "key": 1.5, "d1": 2.2, "d2": 5.0, "h": 0.3},
    "M2.5": {"d": 2.5, "s": 5.0, "k": 1.7, "m": 2.0, "dk": 4.5, "key": 2.0, "d1": 2.7, "d2": 6.0, "h": 0.5},
    "M3": {"d": 3.0, "s": 5.5, "k": 2.0, "m": 2.4, "dk": 5.5, "key": 2.5, "d1": 3.2, "d2": 7.0, "h": 0.5},
    "M4": {"d": 4.0, "s": 7.0, "k": 2.8, "m": 3.2, "dk": 7.0, "key": 3.0, "d1": 4.3, "d2": 9.0, "h": 0.8},
    "M5": {"d": 5.0, "s": 8.0, "k": 3.5, "m": 4.7, "dk": 8.5, "key": 4.0, "d1": 5.3, "d2": 10.0, "h": 1.0},
    "M6": {"d": 6.0, "s": 10.0, "k": 4.0, "m": 5.2, "dk": 10.0, "key": 5.0, "d1": 6.4, "d2": 12.0, "h": 1.6},
    "M8": {"d": 8.0, "s": 13.0, "k": 5.3, "m": 6.8, "dk": 13.0, "key": 6.0, "d1": 8.4, "d2": 16.0, "h": 1.6},
    "M10": {"d": 10.0, "s": 16.0, "k": 6.4, "m": 8.4, "dk": 16.0, "key": 8.0, "d1": 10.5, "d2": 20.0, "h": 2.0},
    "M12": {"d": 12.0, "s": 18.0, "k": 7.5, "m": 10.8, "dk": 18.0, "key": 10.0, "d1": 13.0, "d2": 24.0, "h": 2.5},
    "M16": {"d": 16.0, "s": 24.0, "k": 10.0, "m": 14.8, "dk": 24.0, "key": 14.0, "d1": 17.0, "d2": 30.0, "h": 3.0},
    "M20": {"d": 20.0, "s": 30.0, "k": 12.5, "m": 18.0, "dk": 30.0, "key": 17.0, "d1": 21.0, "d2": 37.0, "h": 3.0},
}
IN = 25.4
# inch sizes (ASME B18): the same dimensions as METRIC's, given in inches here and kept in mm
INCH = {size: {k: v * IN for k, v in dims.items()} for size, dims in {
    "#4-40": {"d": 0.112, "s": 0.25, "k": 0.075, "m": 0.094, "dk": 0.183, "key": 0.094, "d1": 0.125, "d2": 0.312, "h": 0.032},
    "#6-32": {"d": 0.138, "s": 0.3125, "k": 0.093, "m": 0.109, "dk": 0.226, "key": 0.109, "d1": 0.156, "d2": 0.375, "h": 0.049},
    "#8-32": {"d": 0.164, "s": 0.344, "k": 0.110, "m": 0.125, "dk": 0.270, "key": 0.141, "d1": 0.188, "d2": 0.438, "h": 0.049},
    "#10-24": {"d": 0.190, "s": 0.375, "k": 0.120, "m": 0.125, "dk": 0.312, "key": 0.156, "d1": 0.219, "d2": 0.5, "h": 0.049},
    "1/4-20": {"d": 0.25, "s": 0.4375, "k": 0.172, "m": 0.219, "dk": 0.375, "key": 0.1875, "d1": 0.281, "d2": 0.625, "h": 0.065},
    "5/16-18": {"d": 0.3125, "s": 0.5, "k": 0.219, "m": 0.266, "dk": 0.469, "key": 0.25, "d1": 0.344, "d2": 0.688, "h": 0.065},
    "3/8-16": {"d": 0.375, "s": 0.5625, "k": 0.25, "m": 0.328, "dk": 0.5625, "key": 0.3125, "d1": 0.406, "d2": 0.812, "h": 0.065},
    "1/2-13": {"d": 0.5, "s": 0.75, "k": 0.344, "m": 0.4375, "dk": 0.75, "key": 0.375, "d1": 0.531, "d2": 1.062, "h": 0.095},
}.items()}
# fine-pitch screws and nuts: the coarse size's head, nut and washer
FINE = {size: METRIC[size.split("x")[0]] for size in threads.FINE if size.split("x")[0] in METRIC}
SCREWS = {**METRIC, **FINE, **INCH}
INCH_LENGTHS = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]  # inches
SCREW_LENGTHS = [4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100, 120]
PIN_SIZES = {f"Ø{d:g}": float(d) for d in (1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16)}
INCH_PINS = {f'{name}"': float(eval(name)) * IN for name in ("1/16", "3/32", "1/8", "3/16", "1/4", "5/16", "3/8",
                                                               "1/2", "5/8", "3/4")}  # ASME B18.8.2
PIN_SIZES.update(INCH_PINS)
PIN_LENGTHS = [4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 30, 35, 40, 45, 50, 60, 70, 80]
# deep groove ball bearings: (bore d, outside D, width B)
BEARINGS = {
    "623": (3, 10, 4), "624": (4, 13, 5), "625": (5, 16, 5), "626": (6, 19, 6), "607": (7, 19, 6),
    "608": (8, 22, 7), "609": (9, 24, 7), "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9),
    "6003": (17, 35, 10), "6004": (20, 42, 12), "6005": (25, 47, 12), "6200": (10, 30, 9), "6201": (12, 32, 10),
    "6202": (15, 35, 11), "6203": (17, 40, 12), "6204": (20, 47, 14), "6205": (25, 52, 15), "6206": (30, 62, 16),
}
# inch (R-series) bearings: bore, outside and width in inches, kept in mm
INCH_BEARINGS = {name: tuple(round(x * IN, 4) for x in dims) for name, dims in {
    "R2": (0.125, 0.375, 0.156), "R3": (0.1875, 0.5, 0.196), "R4": (0.25, 0.625, 0.196),
    "R6": (0.375, 0.875, 0.219), "R8": (0.5, 1.125, 0.25), "R10": (0.625, 1.375, 0.281),
    "R12": (0.75, 1.625, 0.3125)}.items()}
BEARINGS.update(INCH_BEARINGS)
# ISO 7379 shoulder screws: shoulder Ø -> (its thread, head Ø dk, head height k, key, thread length)
SHOULDER = {"Ø6": ("M5", 10.0, 4.5, 3.0, 9.5), "Ø8": ("M6", 13.0, 5.5, 4.0, 11.0), "Ø10": ("M8", 16.0, 7.0, 5.0, 13.0),
            "Ø12": ("M10", 18.0, 8.0, 6.0, 16.0), "Ø16": ("M12", 24.0, 10.0, 8.0, 18.0),
            "Ø20": ("M16", 30.0, 14.0, 10.0, 22.0)}
SHOULDER_LENGTHS = [6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100]
SET_LENGTHS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 35, 40]

KINDS = {
    "hex_screw": "Hex head screw (ISO 4017)",
    "socket_screw": "Socket head cap screw (ISO 4762)",
    "set_screw": "Set screw, flat point (ISO 4026)",
    "shoulder_screw": "Shoulder screw (ISO 7379)",
    "nut": "Hex nut (ISO 4032)",
    "washer": "Washer (ISO 7089)",
    "pin": "Dowel pin (ISO 8734)",
    "bearing": "Ball bearing (deep groove)",
}
SHORT = {"hex_screw": "Hex screw", "socket_screw": "Socket screw", "set_screw": "Set screw",
         "shoulder_screw": "Shoulder screw", "nut": "Nut", "washer": "Washer", "pin": "Dowel pin", "bearing": "Bearing"}


def is_inch(size: str) -> bool:
    return size in INCH or size in INCH_PINS or size in INCH_BEARINGS


def sizes(kind: str) -> list[str]:
    if kind == "pin":
        return list(PIN_SIZES)
    if kind == "bearing":
        return list(BEARINGS)
    if kind == "shoulder_screw":
        return list(SHOULDER)
    return list(SCREWS)


def lengths(kind: str, size: str) -> list[float]:
    """The standard lengths of a screw or pin of that size (none for the rest)."""
    if kind in ("hex_screw", "socket_screw"):
        d = SCREWS[size]["d"]
        if size in INCH:
            return [round(x * IN, 4) for x in INCH_LENGTHS if 1.5 * d <= x * IN <= 12 * d + 20]
        return [float(x) for x in SCREW_LENGTHS if 1.5 * d <= x <= 12 * d + 20]
    if kind == "set_screw":
        d = SCREWS[size]["d"]
        if size in INCH:
            return [round(x * IN, 4) for x in [0.125, 0.1875] + INCH_LENGTHS if 0.75 * d <= x * IN <= 6 * d]
        return [float(x) for x in SET_LENGTHS if 0.75 * d <= x <= 6 * d]
    if kind == "shoulder_screw":
        d = float(size[1:])
        return [float(x) for x in SHOULDER_LENGTHS if d <= x <= 8 * d]
    if kind == "pin":
        d = PIN_SIZES[size]
        if size in INCH_PINS:
            return [round(x * IN, 4) for x in [0.125, 0.1875] + INCH_LENGTHS if 2 * d <= x * IN <= 10 * d]
        return [float(x) for x in PIN_LENGTHS if 2 * d <= x <= 10 * d]
    return []


def diameter(kind: str, size: str) -> float:
    """What goes in the hole: a screw's or pin's shank, a shoulder screw's shoulder, a bearing's outside."""
    if kind == "pin":
        return PIN_SIZES[size]
    if kind == "bearing":
        return float(BEARINGS[size][1])
    if kind == "shoulder_screw":
        return float(size[1:])
    return SCREWS[size]["d"]


def fits_hole(kind: str, hole: float) -> str | None:
    """The size of `kind` that fits a hole `hole` across: a clearance hole (or a tapped one, by its tap
    drill) for screws, nuts and washers, a tapped one for set screws; a close fit for pins, shoulders and bearings. Metric unless an
    inch size fits it markedly better. None if nothing is near (within a quarter of the hole)."""
    def miss(size):
        if kind in ("pin", "bearing", "shoulder_screw"):
            return abs(diameter(kind, size) - hole)
        m = SCREWS[size]
        d = m["d"]
        tap = abs((threads.minor(size) if size in threads.SIZES else d) - hole)
        if kind != "set_screw" and d < hole <= 1.17 * d + 0.2:  # between the shank and ISO 273's coarse clearance: it passes through
            return min(0.01 * abs(m["d1"] - hole), tap)
        return tap
    names = [s for s in sizes(kind) if s not in FINE]
    metric = [s for s in names if not is_inch(s)]
    inch = [s for s in names if is_inch(s)]
    best = min(metric, key=miss) if metric else None
    if inch:
        other = min(inch, key=miss)
        if best is None or miss(other) < 0.5 * miss(best) and miss(best) > 0.1:
            best = other
    return best if best is not None and miss(best) <= 0.25 * hole else None


def new_part(kind: str = "hex_screw", size: str = "M6", length: float | None = None, threads: bool = False) -> dict:
    """A part's settings, its size and length made standard ones of that kind (threads: cut on a screw
    or nut)."""
    if kind not in KINDS:
        raise ValueError(f"unknown standard part {kind!r}")
    if size not in sizes(kind):
        size = {"pin": "Ø4", "bearing": "608"}.get(kind, "M6")
    ls = lengths(kind, size)
    if ls and (length is None or length <= 0):  # (a standard one about 3 diameters long)
        want = 3 * diameter(kind, size) if kind != "set_screw" else 1.5 * diameter(kind, size)
        length = min(ls, key=lambda x: (abs(x - want), -x))  # (the longer of two as near)
    p = {"kind": kind, "size": size, "length": float(length) if ls else 0.0}
    if threads and kind in THREADED:
        p["threads"] = True
    return p


THREADED = ("hex_screw", "socket_screw", "set_screw", "shoulder_screw", "nut")


def parse_length(text: str) -> float:
    """A typed length in mm: "20", or inches with a " (3/4", 1-1/4", 1.5"). Raises ValueError."""
    from fractions import Fraction
    t = text.strip()
    if t.endswith('"'):
        t = t[:-1].strip()
        whole, _, part = t.partition("-") if "/" in t and "-" in t else ("", "", t)
        value = (Fraction(whole) if whole else 0) + Fraction(part)
        return float(value) * IN
    return float(t)


def length_words(size: str, length: float) -> str:
    """A length as the size reads: mm for metric, inches (in eighths and sixteenths) for inch sizes."""
    if is_inch(size):
        from fractions import Fraction
        f = Fraction(length / IN).limit_denominator(64)
        whole, part = divmod(f.numerator, f.denominator)
        text = (f"{whole}" if whole else "") + (("-" if whole else "") + f"{part}/{f.denominator}" if part else "")
        return (text or "0") + '"'
    return f"{length:g}"


def describe(p: dict) -> str:
    kind, size, length = p["kind"], p["size"], p.get("length", 0.0)
    if kind in ("hex_screw", "socket_screw", "set_screw"):
        return f"{SHORT[kind]} {size} × {length_words(size, length)}"
    if kind == "shoulder_screw":
        return f"Shoulder screw {size} × {length:g} ({SHOULDER[size][0]})"
    if kind == "pin":
        return f"Dowel pin {size} × {length_words(size, length)}"
    if kind == "bearing":
        dims = BEARINGS[size]
        if size in INCH_BEARINGS:
            return f"Bearing {size} ({'×'.join(length_words(size, x) for x in dims)})"
        return "Bearing {} ({:g}×{:g}×{:g})".format(size, *dims)
    return f"{SHORT[kind]} {size}"


# -- making them
def _hex(s: float, height: float, chamfer_top: bool, chamfer_bottom: bool):
    """A hexagon s across flats, height tall from z = 0, its corners turned off at 30° as nuts and
    heads are."""
    from build123d import Cone, Cylinder, Pos, RegularPolygon, extrude
    hexagon = extrude(RegularPolygon(s / 2, 6, major_radius=False), height)
    e = s / np.cos(np.radians(30))  # across corners
    cut = (e - s * 0.95) / 2  # how far in the 30° turn starts, radially
    rise = cut * np.tan(np.radians(30)) * 2
    rise = min(rise, height * 0.45)
    shape = hexagon
    try:
        if chamfer_top:
            shape = shape & (Pos(0, 0, height / 2 - rise / 2) * Cylinder(e / 2, height - rise)
                             + Pos(0, 0, height - rise / 2) * Cone(e / 2, s * 0.95 / 2, rise))
        if chamfer_bottom:
            shape = shape & (Pos(0, 0, height / 2 + rise / 2) * Cylinder(e / 2, height - rise)
                             + Pos(0, 0, rise / 2) * Cone(s * 0.95 / 2, e / 2, rise))
    except Exception:  # (a plain hexagon then)
        shape = hexagon
    return shape


def _rod(d: float, length: float, end: float):
    """A round rod d across from z = 0 down to -length, its far end chamfered by `end`."""
    from build123d import Cylinder, Pos, chamfer
    rod = Pos(0, 0, -length / 2) * Cylinder(d / 2, length)
    if end > 0:
        low = [e for e in rod.edges() if abs(e.center().Z + length) < 1e-6]
        rod = chamfer(low, min(end, d / 2 * 0.9, length * 0.4))
    return rod


def make(p: dict):
    """The part's solid, along Z as described above."""
    from build123d import Cylinder, Pos, RegularPolygon, extrude, fillet
    kind, size, length = p["kind"], p["size"], float(p.get("length", 0.0))
    if kind in ("hex_screw", "socket_screw"):
        m = SCREWS[size]
        d = m["d"]
        shank = _rod(d, length, 0.1 * d)
        if kind == "hex_screw":
            head = _hex(m["s"], m["k"], True, False)
        else:
            head = Pos(0, 0, d / 2) * Cylinder(m["dk"] / 2, d)
            try:
                top = [e for e in head.edges() if abs(e.center().Z - d) < 1e-6]
                head = fillet(top, 0.08 * d)
            except Exception:
                pass
            socket = Pos(0, 0, d - 0.55 * d) * extrude(RegularPolygon(m["key"] / 2, 6, major_radius=False), 0.55 * d + 0.01)
            head = head - socket
        screw = (head + shank).clean().solids()[0]
        return _threaded(screw, size, d / 2) if p.get("threads") else screw
    if kind == "set_screw":  # all of it in the hole, its socket at the top (z = 0)
        d = SCREWS[size]["d"]
        rod = _rod(d, length, 0.1 * d)
        top = [e for e in rod.edges() if abs(e.center().Z) < 1e-6]
        try:
            from build123d import chamfer
            rod = chamfer(top, min(0.1 * d, length * 0.2))
        except Exception:
            pass
        key = max(0.5 * d, 0.7)
        deep = min(0.6 * d, length * 0.6)
        rod = (rod - Pos(0, 0, -deep) * extrude(RegularPolygon(key / 2, 6, major_radius=False), deep + 0.01)).solids()[0]
        return _threaded(rod, size, d / 2) if p.get("threads") else rod
    if kind == "shoulder_screw":  # the head above, the shoulder (length long) and then its thread below
        thread, dk, k, key, tl = SHOULDER[size]
        ds, dt = float(size[1:]), threads.nominal(thread)
        head = Pos(0, 0, k / 2) * Cylinder(dk / 2, k)
        try:
            head = fillet([e for e in head.edges() if abs(e.center().Z - k) < 1e-6], 0.06 * dk)
        except Exception:
            pass
        head = head - Pos(0, 0, k - 0.3 * k) * extrude(RegularPolygon(key / 2, 6, major_radius=False), 0.6 * k + 0.01)
        shoulder = Pos(0, 0, -length / 2) * Cylinder(ds / 2, length)
        tip = Pos(0, 0, -length) * _rod(dt, tl, 0.1 * dt)
        screw = (head + shoulder + tip).clean().solids()[0]
        return _threaded(screw, thread, dt / 2) if p.get("threads") else screw
    if kind == "nut":
        m = SCREWS[size]
        hole = threads.minor(size) if p.get("threads") else m["d"]
        nut = (_hex(m["s"], m["m"], True, True) - Pos(0, 0, m["m"] / 2) * Cylinder(hole / 2, m["m"] * 2)).solids()[0]
        return _threaded(nut, size, hole / 2) if p.get("threads") else nut
    if kind == "washer":
        m = SCREWS[size]
        return Pos(0, 0, m["h"] / 2) * (Cylinder(m["d2"] / 2, m["h"]) - Cylinder(m["d1"] / 2, m["h"] * 2))
    if kind == "pin":
        d = PIN_SIZES[size]
        pin = Pos(0, 0, length / 2) * _rod(d, length, 0.15 * d)
        top = [e for e in pin.edges() if abs(e.center().Z - length / 2) < 1e-6]
        try:
            from build123d import chamfer
            pin = chamfer(top, min(0.15 * d, length * 0.2))
        except Exception:
            pass
        return pin
    if kind == "bearing":
        d, D, B = (float(x) for x in BEARINGS[size])
        ring = Pos(0, 0, -B / 2) * (Cylinder(D / 2, B) - Cylinder(d / 2, B * 2))
        # the seals between the rings, set in a little from each side
        gap = (D - d) / 2
        inner, outer = d / 2 + 0.3 * gap, D / 2 - 0.3 * gap
        depth = min(0.06 * B + 0.1, B * 0.2)
        groove = Cylinder(outer, depth) - Cylinder(inner, depth * 2)
        ring = ring - Pos(0, 0, -depth / 2) * groove - Pos(0, 0, -B + depth / 2) * groove
        return ring
    raise ValueError(f"unknown standard part {kind!r}")


def _threaded(solid, size: str, r: float):
    """`solid` with the thread cut on its round face of radius r (a screw's shank, a nut's hole)."""
    faces = [f for f in solid.faces() if f.geom_type.name == "CYLINDER" and abs(float(f.radius) - r) < 1e-6]
    if not faces:
        raise ValueError("no round face to thread")
    face = max(faces, key=lambda f: f.area)
    return threads.cut(solid, face, threads.new_thread(size))


def placed(p: dict):
    """The part made and put where its settings say: its z = 0 on "at" (and on each point of "also":
    a copy in every hole of a pattern), "lift" back out of the hole (a washer under it), its -Z along
    "dir"."""
    from build123d import Compound, Plane
    shape = make(p)
    at, way = p.get("at"), p.get("dir")
    if at is None or way is None:
        return shape
    way = np.asarray(way, float)
    way = way / np.linalg.norm(way)
    lift = float(p.get("lift", 0.0))
    copies = []
    for point in [at] + list(p.get("also", [])):
        origin = np.asarray(point, float) - way * lift
        copies.append(Plane(origin=tuple(map(float, origin)), z_dir=tuple(map(float, -way))).location * shape)
    return copies[0] if len(copies) == 1 else Compound([s for c in copies for s in c.solids()])


def component_data(p: dict) -> dict:
    """A component step's `imported` settings for the part."""
    shape = placed(p)
    return {"name": describe(p), "format": "library", "bodies": len(shape.solids()), "brep": imports.pack(shape),
            "library": dict(p)}


def like_holes(part, edge, at, way) -> list[list]:
    """The rims of the other holes like the one whose rim `edge` is (at `at`, going in along `way`):
    as wide, going in the same way, their rims on the same face's plane. Their centres, nearest first."""
    from build123d import GeomType
    at, way = np.asarray(at, float), np.asarray(way, float)
    r = float(edge.radius)
    out = []
    for e in part.edges():
        if e.geom_type != GeomType.CIRCLE or abs(float(e.radius) - r) > 1e-6:
            continue
        c = np.asarray(tuple(e.arc_center), float)
        n = np.asarray(tuple(e.normal()), float)
        if abs(abs(float(n @ way)) - 1) > 1e-6 or abs(float((c - at) @ way)) > 1e-6 or np.linalg.norm(c - at) < 1e-6:
            continue
        hit = on_hole(part, e)
        if hit is None or float(np.asarray(hit[1]) @ way) < 0.999:
            continue
        if not any(np.linalg.norm(c - np.asarray(o)) < 1e-6 for o in out):
            out.append(c.round(6).tolist())
    return sorted(out, key=lambda c: float(np.linalg.norm(np.asarray(c) - at)))


def through(part, at, way, r: float) -> float | None:
    """How deep the hole at `at` (radius r, going in along `way`) goes, if it goes right through:
    the material's thickness beside it, when nothing is in the hole along its axis that far (a blind
    hole has its bottom there). None if it is blind."""
    from build123d import Axis
    at, way = np.asarray(at, float), np.asarray(way, float)

    def depths(start):
        hits = part.find_intersection_points(Axis(tuple(start), tuple(way)))
        return sorted(d for d in (float((np.asarray(tuple(p), float) - start) @ way) for p, _n in hits) if d > 1e-6)

    beside = depths(at + _side(way) * (r + max(0.25 * r, 0.05)) + way * 1e-3)  # (in the material by it)
    if not beside:
        return None
    thick = beside[0] + 1e-3  # (to the far face)
    inside = depths(at + way * 1e-3)
    if any(d < thick - 2e-3 for d in inside):
        return None  # (the hole's bottom)
    return round(thick, 6)


def _side(way):
    a = np.cross(way, [1.0, 0, 0] if abs(way[0]) < 0.9 else [0, 1.0, 0])
    return a / np.linalg.norm(a)


def on_hole(part, edge) -> tuple[list, list] | None:
    """Where a part put on a round edge goes: (the circle's centre, the way down into the material
    from it), or None if the edge isn't a circle on the model."""
    from build123d import GeomType
    if edge is None or edge.geom_type != GeomType.CIRCLE:
        return None
    centre = np.asarray(tuple(edge.arc_center), float)
    r = float(edge.radius)
    n = np.asarray(tuple(edge.normal()), float)
    n = n / np.linalg.norm(n)
    side = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    side = side / np.linalg.norm(side)
    probe = max(0.25 * r, 0.05)
    best = None
    for sign in (1.0, -1.0):
        inside = 0
        for k in range(8):  # round the hole, a little way past its rim
            a = k * np.pi / 4
            radial = side * np.cos(a) + np.cross(n, side) * np.sin(a)
            pt = centre + radial * (r + probe) + sign * n * probe
            inside += part.is_inside(tuple(pt))
        if best is None or inside > best[0]:
            best = (inside, sign)
    if not best or best[0] == 0:
        return None
    return centre.round(6).tolist(), (best[1] * n).round(9).tolist()
