"""Modelled threads on a round face: outside on a rod (a bolt) or inside a hole (a nut). ISO metric
coarse (M2, M6…) and fine (M8x1, M10x1.25…), and Unified coarse inch sizes (UNC: #4-40, 1/4-20…), all
with the 60° profile.

The thread is cut as a helical groove with the ISO 68-1 60° profile. The groove is swept one turn
at a time: OpenCascade's booleans with a single sweep over many turns are unreliable (they can
quietly leave the body unchanged or cut away all of it), and a turn at a time is not."""
from __future__ import annotations

import math

import numpy as np
from build123d import Axis, Face, GeomType, Helix, Location, Plane, Solid, Vector, Wire

# ISO 261 coarse pitches (mm)
COARSE = {"M1.6": 0.35, "M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25,
          "M10": 1.5, "M12": 1.75, "M14": 2.0, "M16": 2.0, "M20": 2.5, "M24": 3.0}
# Unified coarse (ASME B1.1): size -> (major diameter in inches, threads per inch)
UNC = {"#2-56": (0.086, 56), "#4-40": (0.112, 40), "#6-32": (0.138, 32), "#8-32": (0.164, 32),
       "#10-24": (0.190, 24), "1/4-20": (0.25, 20), "5/16-18": (0.3125, 18), "3/8-16": (0.375, 16),
       "7/16-14": (0.4375, 14), "1/2-13": (0.5, 13), "5/8-11": (0.625, 11), "3/4-10": (0.75, 10)}
# ISO 261 fine pitches: the size names its pitch (a fine size is only ever picked, never guessed)
FINE = {"M6x0.75": 0.75, "M8x1": 1.0, "M10x1": 1.0, "M10x1.25": 1.25, "M12x1.25": 1.25, "M12x1.5": 1.5,
        "M14x1.5": 1.5, "M16x1.5": 1.5, "M20x1.5": 1.5, "M20x2": 2.0, "M24x2": 2.0}
SIZES = list(COARSE) + list(FINE) + list(UNC)
TAN30 = math.tan(math.radians(30))
EXTERNAL_DEPTH = 0.6134  # x pitch: from the crest to the root of a bolt's thread
MAX_TURNS = 400


def nominal(size: str) -> float:
    """The major diameter (mm)."""
    if size in UNC:
        return UNC[size][0] * 25.4
    return float(size[1:].split("x")[0])


def pitch(size: str) -> float:
    """The pitch (mm): ISO's, or an inch over the threads per inch."""
    if size in UNC:
        return 25.4 / UNC[size][1]
    return FINE[size] if size in FINE else COARSE[size]


def minor(size: str) -> float:
    """A nut's minor diameter (the tap drill, roughly)."""
    return nominal(size) - 1.0825 * pitch(size)


def size_words(size: str) -> str:
    """How a size reads: M6x1, M8x1 fine, or 1/4-20 UNC."""
    if size in FINE:
        return f"{size} fine"
    return f"{size} UNC" if size in UNC else f"{size}x{COARSE[size]:g}"


def new_thread(size: str = "M5") -> dict:
    return {"size": size, "left": False, "lead_in": True}


def describe(t: dict, length: float, unit=None) -> str:
    hand = ", left-hand" if t.get("left") else ""
    span = f", {unit.fmt(length) if unit else f'{length:g} mm'}" if length > 0 else ""
    return f"Thread {size_words(t['size'])}{hand}{span}"


class Round:
    """A round face's axis, radius, side and extent along the axis."""

    def __init__(self, face):
        if face.geom_type != GeomType.CYLINDER:
            raise ValueError("a thread needs a round (cylindrical) face")
        axis = face.axis_of_rotation
        self.origin = np.array(tuple(axis.position), float)
        self.dir = np.array(tuple(axis.direction), float)
        self.dir /= np.linalg.norm(self.dir)
        p = np.array(tuple(face.center()), float)
        radial = (p - self.origin) - ((p - self.origin) @ self.dir) * self.dir
        self.r = float(face.radius) if face.radius else float(np.linalg.norm(radial))
        # outward normal pointing away from the axis: a rod's outside; toward it: a hole's wall
        mid = face.position_at(0.5, 0.5)
        m = np.array(tuple(mid), float)
        rad = (m - self.origin) - ((m - self.origin) @ self.dir) * self.dir
        self.external = float(np.array(tuple(face.normal_at(mid)), float) @ rad) > 0
        ts = [float((np.array(tuple(v), float) - self.origin) @ self.dir) for v in face.vertices()]
        ts += [float((np.array(tuple(e @ 0.5), float) - self.origin) @ self.dir) for e in face.edges()]
        self.t0, self.t1 = min(ts), max(ts)

    def at(self, t: float, rho: float, angle: float = 0.37) -> Vector:
        """A point at height t along the axis, rho from it."""
        a = np.cross(self.dir, [1.0, 0, 0] if abs(self.dir[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(self.dir, a)
        p = self.origin + t * self.dir + rho * (math.cos(angle) * a + math.sin(angle) * b)
        return Vector(*p)


def default_size(face) -> str:
    """The ISO size that fits a round face: a rod's diameter, or a hole's as a tap drill."""
    rd = Round(face)
    d = 2 * rd.r
    fits = []
    for s in SIZES:
        try:
            _profile(rd, s)
            fits.append(s)
        except ValueError:
            pass
    key = (lambda s: abs(nominal(s) - d)) if rd.external else (lambda s: abs(minor(s) - d))
    metric = min([s for s in fits if s in COARSE] or list(COARSE), key=key)
    inch = [s for s in fits if s in UNC]
    if inch:  # an inch size only when it fits the face exactly and no metric one does (a 1/4" rod)
        best = min(inch, key=key)
        if key(best) < 0.01 and key(metric) > 0.1:
            return best
    return metric


def _profile(rd: Round, size: str) -> tuple[list, float]:
    """The groove's corners (radius, offset along the axis) and its depth."""
    P, D = pitch(size), nominal(size)
    pitch_r = D / 2 - 0.32476 * P  # where groove and thread are equally wide
    e = 0.05 * P  # the groove starts a little outside the material
    if rd.external:
        crest, root = rd.r, D / 2 - EXTERNAL_DEPTH * P
        if root >= crest - 0.05 * P:
            raise ValueError(f"the rod (Ø{2 * rd.r:g}) is too thin for {size}")
        if crest > D / 2 + 0.25 * P:
            raise ValueError(f"the rod (Ø{2 * rd.r:g}) is too thick for {size}")

        def width(rho):
            return P / 2 + 2 * TAN30 * (rho - pitch_r)
        base, apex = crest + e, root
    else:
        wall, major = rd.r, D / 2
        if wall >= major - 0.05 * P:
            raise ValueError(f"the hole (Ø{2 * rd.r:g}) is too wide for {size}")
        if wall < minor(size) / 2 - 0.5 * P:
            raise ValueError(f"the hole (Ø{2 * rd.r:g}) is too narrow for {size}")

        def width(rho):
            return P / 2 - 2 * TAN30 * (rho - pitch_r)
        base, apex = wall - e, major
    wb, wa = min(width(base), 0.95 * P), max(width(apex), 0.02 * P)
    return [(base, -wb / 2), (apex, -wa / 2), (apex, wa / 2), (base, wb / 2)], abs(apex - (base + (-e if rd.external else e)))


def _is_free(body, rd: Round, t: float, outward: float, depth: float) -> bool:
    """Whether the thread can run out past the end at t (no material just beyond it in the groove)."""
    rho = rd.r - depth / 2 if rd.external else rd.r + depth / 2
    return not any(body.is_inside(rd.at(t + outward * 0.3 * depth + outward * 1e-3, rho, a)) for a in (0.37, 2.4, 4.5))


def cut(body, face, t: dict, length: float = 0.0):
    """`body` with the thread cut on its round `face` (`length` from the free end; 0: all of it)."""
    size = t["size"]
    if size not in SIZES:
        raise ValueError(f"unknown thread size {size}")
    rd = Round(face)
    P = pitch(size)
    pts, depth = _profile(rd, size)
    span = rd.t1 - rd.t0
    if span < P:
        raise ValueError(f"the face is shorter than one turn ({P:g} mm)")
    free0 = _is_free(body, rd, rd.t0, -1, depth)
    free1 = _is_free(body, rd, rd.t1, +1, depth)
    a, b = rd.t0, rd.t1
    if 0 < length < span:  # from the free end (the far end along the axis if both or neither are)
        if free0 and not free1:
            b = a + length
            free1 = False
        else:
            a = b - length
            free0 = False
    a -= 1.5 * P if free0 else 0.0
    b += 1.5 * P if free1 else 0.0
    turns = (b - a) / P
    if turns > MAX_TURNS:
        raise ValueError(f"that's {turns:.0f} turns: more than {MAX_TURNS}")
    place = Plane(origin=tuple(rd.origin + a * rd.dir), z_dir=tuple(rd.dir))
    tools = []
    z = 0.0
    while z < b - a - 1e-9:
        n = min(P, b - a - z)
        h = Helix(P, n, rd.r, center=(0, 0, z), lefthand=bool(t.get("left")))
        s = h @ 0
        prof = Face(Wire.make_polygon([Vector(x, 0, s.Z + dz) for x, dz in pts], close=True))
        tools.append(place.from_local_coords(Solid.sweep(prof, h, is_frenet=True)))
        z += P
    before = body.volume
    try:
        out = body.cut(*tools).clean()
    except Exception as e:
        raise ValueError(f"couldn't cut the thread ({e})") from e
    solids = [s for s in out.solids() if s.volume > 1e-9]
    expect = _groove_area(pts, rd) * 2 * math.pi * rd.r * (b - a) / P * 0.5
    removed = before - sum(s.volume for s in solids)
    if len(solids) != 1 or not solids[0].is_valid or removed < 0.2 * expect or removed > 3 * expect:
        raise ValueError("the thread didn't cut cleanly (try another length)")
    out = solids[0]
    if t.get("lead_in", True):
        out = _lead_in(out, rd, depth, (rd.t0 if free0 else None, rd.t1 if free1 else None))
    return out


def _groove_area(pts, rd) -> float:
    (rb, wb), (ra, wa) = (pts[0][0], 2 * abs(pts[0][1])), (pts[1][0], 2 * abs(pts[1][1]))
    return abs(ra - rb) * (wb + wa) / 2


def _lead_in(body, rd: Round, depth: float, ends):
    """Bevel the thread's start at free ends: a 45° ring cut, as deep as the thread."""
    d = depth * 1.05
    for k, t in enumerate(ends):
        if t is None:
            continue
        out = 1 if k == 1 else -1  # the end faces this way along the axis
        lip = t + out * 1e-3  # just past the end
        if rd.external:  # off the rod's corner: the 45° side meets the rod d in from its end
            tri = [(rd.r - d, lip), (rd.r + d, lip), (rd.r + d, t - out * 2 * d)]
        else:  # off the hole's mouth
            tri = [(rd.r + d, lip), (max(rd.r - d, 1e-3), lip), (max(rd.r - d, 1e-3), t - out * 2 * d)]
        plane = Plane(origin=tuple(rd.origin), x_dir=tuple(_perp(rd.dir)), z_dir=tuple(np.cross(_perp(rd.dir), rd.dir)))
        prof = Face(Wire.make_polygon([plane.from_local_coords(Vector(rho, h, 0)) for rho, h in tri], close=True))
        ring = Solid.revolve(prof, 360, Axis(tuple(rd.origin), tuple(rd.dir)))
        before = body.volume
        try:
            cut = body.cut(ring).clean()
            solids = [s for s in cut.solids() if s.volume > 1e-9]
        except Exception:
            solids = []
        if len(solids) != 1 or not solids[0].is_valid or not 0 < before - solids[0].volume < 0.5 * before:
            raise ValueError("can't bevel the thread's start here; turn Lead-in off")
        body = solids[0]
    return body


def _perp(v):
    a = np.cross(v, [1.0, 0, 0] if abs(v[0]) < 0.9 else [0, 1.0, 0])
    return a / np.linalg.norm(a)
