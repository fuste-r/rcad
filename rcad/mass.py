"""Mass properties: each body's mass from its volume and density (its material's, or one of its own),
its centre of gravity and its moments of inertia; and the same for several bodies together (an
assembly, or what is selected). Worked out from the B-rep (exact), not the mesh.

Densities are in g/cm³. A body with no material is counted as plastic (ABS, 1.05 g/cm³), and says
so. Masses are in grams (kilograms from 1000 g) with millimetres, pounds with inches; moments of
inertia about the centre of gravity in kg·mm² (lb·in²)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from . import rendering
from .units import MM, Unit

# g/cm³ for each rendering.MATERIALS key (typical values)
DENSITY = {"plastic": 1.05, "matte": 1.20, "metal": 7.85, "steel": 7.85, "aluminium": 2.70, "brass": 8.50,
           "copper": 8.96, "gold": 19.32, "wood": 0.60, "glass": 2.50}
DENSITY_NAMES = {"plastic": "ABS plastic", "matte": "rubber", "metal": "steel", "steel": "steel",
                 "aluminium": "aluminium", "brass": "brass", "copper": "copper", "gold": "gold", "wood": "pine",
                 "glass": "glass"}
LB = 453.59237  # g
IN = 25.4  # mm


def density(look: dict | None, custom: dict | None = None) -> float:
    """A body's density (g/cm³): its own, or its material's (one of the project's own, custom, or
    built in; plastic when it has none)."""
    look = look or {}
    own = look.get("density")
    if own:
        return float(own)
    key = look.get("material") or rendering.DEFAULT
    if custom and key in custom and custom[key].get("density"):
        return float(custom[key]["density"])
    return DENSITY.get(key, DENSITY[rendering.DEFAULT])


def material_name(look: dict | None, custom: dict | None = None) -> str:
    """What the body is counted as being made of."""
    look = look or {}
    named = rendering.name(look.get("material"), custom)
    if look.get("density"):
        return f"{named} ({float(look['density']):g} g/cm³)"
    return named


@dataclass
class Props:
    volume: float  # mm³
    mass: float  # g
    centre: np.ndarray  # (3,) mm: the centre of gravity
    inertia: np.ndarray  # (3, 3) g·mm² about the centre of gravity, along X, Y, Z


def body(solid, rho: float) -> Props:
    """One body's mass properties at density rho (g/cm³)."""
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, g)
    vol = float(g.Mass())  # (at density 1: the volume)
    c = g.CentreOfMass()
    m = g.MatrixOfInertia()  # (about the centre of mass, at density 1: mm⁵)
    per_mm3 = rho / 1000.0  # g/mm³
    inertia = np.array([[m.Value(r, k) for k in (1, 2, 3)] for r in (1, 2, 3)]) * per_mm3
    return Props(vol, vol * per_mm3, np.array([c.X(), c.Y(), c.Z()]), inertia)


def together(parts: list[Props]) -> Props | None:
    """Several bodies as one: masses added, the centre of gravity weighted by mass, and the moments of
    inertia moved to it (the parallel axis theorem)."""
    if not parts:
        return None
    mass = sum(p.mass for p in parts)
    vol = sum(p.volume for p in parts)
    if mass <= 0:
        return Props(vol, 0.0, np.mean([p.centre for p in parts], axis=0), np.zeros((3, 3)))
    centre = sum(p.mass * p.centre for p in parts) / mass
    inertia = np.zeros((3, 3))
    for p in parts:
        d = p.centre - centre
        inertia += p.inertia + p.mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return Props(vol, mass, centre, inertia)


def of_bodies(solids: list, looks: dict, indices=None, custom: dict | None = None) -> tuple[list[tuple[int, Props]], Props | None]:
    """([(body, its Props)], all of them together) for these bodies (all when indices is None)."""
    picked = range(len(solids)) if indices is None else [b for b in indices if 0 <= b < len(solids)]
    each = [(b, body(solids[b], density(looks.get(b), custom))) for b in picked]
    return each, together([p for _b, p in each])


def fmt_mass(grams: float, unit: Unit = MM) -> str:
    if unit.name == "in":
        return f"{grams / LB:.4g} lb"
    return f"{grams / 1000:.4g} kg" if grams >= 1000 else f"{grams:.4g} g"


def fmt_inertia(i_gmm2: float, unit: Unit = MM) -> str:
    if unit.name == "in":
        return f"{i_gmm2 / LB / IN ** 2:.4g} lb·in²"
    return f"{i_gmm2 / 1000:.4g} kg·mm²"


def fmt_point(p, unit: Unit = MM) -> str:
    x, y, z = (f"{round(float(c) / unit.mm, unit.decimals) + 0.0:g}" for c in p)
    return f"X {x} · Y {y} · Z {z} {unit.name}"


def summary(p: Props, unit: Unit = MM) -> list[str]:
    """Lines saying a Props: mass, centre of gravity, moments of inertia."""
    ix, iy, iz = (fmt_inertia(float(p.inertia[k, k]), unit) for k in range(3))
    return [f"Mass {fmt_mass(p.mass, unit)}", f"Centre of gravity {fmt_point(p.centre, unit)}",
            f"Inertia about it: Ixx {ix} · Iyy {iy} · Izz {iz}"]
