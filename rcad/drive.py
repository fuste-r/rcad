"""Driving joints: moving a hinge, slider or cylindrical joint through its range (its limits, or a
whole turn and the model's size when it has none) and checking at each position which bodies
overlap. The joint is a step like any other: driving it changes its Turn and Slide, and a sweep puts
them back as they were. The window side is drive_tool.py."""
from __future__ import annotations

import math

from . import refs
from .kernel import Document, interference

DOFS = {"hinge": ["turn"], "slider": ["slide"], "cylindrical": ["turn", "slide"]}
ATTR = {"turn": "angle", "slide": "value"}
LIMIT = {"turn": "angle", "slide": "value"}  # (joint["lo_angle"], joint["hi_value"]…)
STEPS = 36  # positions a sweep looks at, between the two ends (so 37 in all)


def movable_joints(doc: Document) -> list[int]:
    """The steps that are joints which turn or slide, applied and working."""
    return [i for i, f in enumerate(doc.features[:doc.applied])
            if f.kind == "joint" and (f.joint or {}).get("type") in DOFS and i not in doc.errors and dofs(f)]


def dofs(f) -> list[str]:
    """What can be driven of joint step f: its turn and slide, less any worked out from another
    joint (coupled: see kernel.COUPLINGS) or, a screw's slide, from its own turn."""
    j = f.joint or {}
    out = DOFS.get(j.get("type"), [])
    return [d for d in out if d not in derived(f)]


def derived(f) -> set[str]:
    """The turn or slide of joint step f that follows from something else (see kernel._couple)."""
    j = f.joint or {}
    kind, couple = j.get("type"), j.get("couple")
    if not couple:
        return set()
    if couple == "screw":
        return {"slide"}
    if couple == "gear":
        return {"turn"}
    # a rack and pinion: whichever of its own it has (a cylindrical one: the slide, from a turn)
    return {"turn"} if kind == "hinge" else {"slide"}


def followers(doc: Document, i: int) -> list[int]:
    """The joints coupled to joint step i, and to them in turn (they move when it is driven)."""
    out, todo = [], [i]
    while todo:
        k = todo.pop()
        for j, g in enumerate(doc.features):
            if g.kind == "joint" and (g.joint or {}).get("follows") == k and (g.joint or {}).get("couple") \
                    and j not in out:
                out.append(j)
                todo.append(j)
    return sorted(out)


def joint_body(doc: Document, i: int) -> int | None:
    """The body joint step i moves (its number in the model)."""
    f = doc.features[i]
    before = doc.step_shapes(i)[0]
    if before is None or not f.ref_sigs:
        return None
    scale = max(float(before.bounding_box().diagonal), 1e-6)
    try:
        return refs.resolve_body(before.solids(), f.ref_sigs[0], scale)
    except refs.RefError:
        return None


def joint_for(doc: Document, body: int | None) -> int | None:
    """The joint that moves `body` (the last one, if several do), or else the last movable joint."""
    joints = movable_joints(doc)
    if body is not None:
        mine = [i for i in joints if joint_body(doc, i) == body]
        if mine:
            return mine[-1]
    return joints[-1] if joints else None


def joint_range(doc: Document, i: int, dof: str) -> tuple[float, float]:
    """(from, to) to drive a joint through: its limits, or else -180° to 180° for a turn and as far
    as half the model's size each way for a slide."""
    f = doc.features[i]
    j = f.joint or {}
    lo, hi = j.get(f"lo_{LIMIT[dof]}"), j.get(f"hi_{LIMIT[dof]}")
    if dof == "turn":
        far = 180.0
    else:
        size = float(doc.part.bounding_box().diagonal) if doc.part is not None else 100.0
        far = float(max(10, math.ceil(size / 2 / 10) * 10))  # (to the next 10 mm)
    lo = -far if lo is None else float(lo)
    hi = far if hi is None else float(hi)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def positions(lo: float, hi: float, steps: int = STEPS) -> list[float]:
    return [lo + (hi - lo) * k / steps for k in range(steps + 1)]


def sweep(doc: Document, i: int, dof: str, values: list[float]) -> list[tuple[float, list | None]]:
    """Joint step i set to each value in turn (its Turn or Slide): [(value, [(body, body, overlap mm³)]
    or None where the step fails)]. The joint is put back as it was afterwards."""
    f = doc.features[i]
    attr = ATTR[dof]
    keep = getattr(f, attr)
    out = []
    try:
        for v in values:
            setattr(f, attr, float(v))
            f.version += 1
            doc.rebuild()
            out.append((float(v), None if i in doc.errors else interference(doc.part)))
    finally:
        setattr(f, attr, keep)
        f.version += 1
        doc.rebuild()
    return out


def overlap_report(samples: list[tuple[float, list | None]], names: dict, dof: str, unit_name: str = "mm") -> list[str]:
    """What a sweep found, in words: for each two bodies that overlap somewhere, from where to where
    (as far as the positions looked at show) and where most."""
    inch = unit_name == "in"

    def where(v: float) -> str:
        if dof == "turn":
            return f"{v:g}°"
        return f"{v / 25.4:.4g} in" if inch else f"{v:g} mm"

    def much(vol: float) -> str:
        return f"{vol / 25.4 ** 3:.4g} in³" if inch else f"{vol:.4g} mm³"

    pairs = sorted({(a, b) for _v, found in samples if found for a, b, _vol in found})
    lines = []
    for a, b in pairs:
        runs, run, most = [], None, (0.0, None)
        for v, found in samples:
            vol = next((x for p, q, x in (found or []) if (p, q) == (a, b)), None)
            if vol is not None:
                run = [v, v] if run is None else [run[0], v]
                if vol > most[0]:
                    most = (vol, v)
            elif run is not None:
                runs.append(run)
                run = None
        if run is not None:
            runs.append(run)
        spans = ", ".join(where(r[0]) if r[0] == r[1] else f"{where(r[0])} to {where(r[1])}" for r in runs)
        lines.append(f"{names.get(a, f'Body {a + 1}')} and {names.get(b, f'Body {b + 1}')} overlap at {spans} "
                     f"(most: {much(most[0])} at {where(most[1])})")
    failed = [v for v, found in samples if found is None]
    if failed:
        lines.append(f"The joint can't go to {', '.join(where(v) for v in failed[:4])}"
                     f"{'…' if len(failed) > 4 else ''}")
    return lines
