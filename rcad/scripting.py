"""What Python typed in the 🐍 Console (or run as a macro) works with: the model as steps, its
variables and bodies, and build123d to make shapes to add. Everything a run changes in the project
is one undo step (see console.py).

    box = bd.Box(20, 10, 5)                     build123d, as `bd`
    add(box, "Block")                           a new body (a step of its own, kept apart)
    add(bd.Pos(0, 0, 5) * bd.Cylinder(3, 4), "Peg", join=True)   joined to the model instead
    var("width", 40)                            set a variable (dimensions typed with it follow)
    var("width")                                read one
    steps()                                     [(number, label)] of the history
    change(3, value=12)                         a step's size (extrude distance, fillet radius…)
    bodies()                                    the model's solids
    mass()                                      the mass properties of them all (mass.Props)
    select(0, 2)                                select bodies
    export("part.step")                         STEP, STL, 3MF, BREP… by its name
    win, doc                                    the window and its document, for anything else
"""
from __future__ import annotations

import math

import numpy as np

from . import imports, mass
from .kernel import Feature


class Model:
    """The project of one window, as a macro sees it. Its methods are the names in the console."""

    def __init__(self, win):
        self.win = win

    @property
    def doc(self):
        return self.win.doc

    def add(self, shape, name: str = "Script", join: bool = False) -> int:
        """Add a build123d shape as a step: a body of its own (or joined to the model). Its number."""
        if shape is None or not hasattr(shape, "wrapped"):
            raise TypeError("add() takes a build123d shape (bd.Box(10, 10, 10), say)")
        solids = shape.solids() if hasattr(shape, "solids") else []
        if not solids:
            raise ValueError("the shape has no solid to add")
        kind = "import" if join else "component"
        f = Feature(kind, name, imported={"name": name, "format": "script", "bodies": len(solids),
                                         "brep": imports.pack(shape)})
        i = self.doc.add(f)
        self.doc.rebuild()
        if i in self.doc.errors:
            raise ValueError(f"step {i} ({name}) failed: {self.doc.errors[i]}")
        return i

    def var(self, name: str, value: float | None = None):
        """A variable's value; with a value, set it (and what is typed with it follows)."""
        if value is None:
            if name not in self.doc.variables:
                raise KeyError(f"no variable {name!r} (there are: {', '.join(self.doc.variables) or 'none'})")
            return self.doc.variables[name]
        values = dict(self.doc.variables)
        values[name] = float(value)
        self.doc.follow_variables(values)
        self.doc.rebuild()
        return float(value)

    def steps(self) -> list[tuple[int, str]]:
        unit = self.win.unit
        return [(i, (f.name + ": " if f.name else "") + f.label(unit)) for i, f in enumerate(self.doc.features)]

    def step(self, i: int) -> Feature:
        return self.doc.features[i]

    def change(self, i: int, **attrs) -> Feature:
        """Change step i's settings (its value, angle, taper…) and rebuild."""
        f = self.doc.features[i]
        for k, v in attrs.items():
            if not hasattr(f, k):
                raise AttributeError(f"a {f.kind} step has no {k!r}")
            setattr(f, k, v)
            f.exprs.pop(k, None)  # (a size set here no longer follows a formula)
        f.version += 1
        self.doc.rebuild()
        if i in self.doc.errors:
            raise ValueError(f"step {i} fails: {self.doc.errors[i]}")
        return f

    def bodies(self) -> list:
        return list(self.doc.part.solids()) if self.doc.part is not None else []

    def mass(self, bodies=None):
        solids = self.bodies()
        if not solids:
            return None
        return mass.of_bodies(solids, self.doc.body_looks(), bodies, self.doc.materials)[1]

    def select(self, *bodies: int):
        self.win.select_bodies(list(bodies))

    def export(self, path: str) -> str:
        self.doc.export(path)
        return path

    def namespace(self) -> dict:
        """The names a console line or macro sees (kept between lines, with whatever they set)."""
        import build123d as bd
        ns = {"bd": bd, "np": np, "math": math, "win": self.win, "model": self}
        for name in ("add", "var", "steps", "step", "change", "bodies", "mass", "select", "export"):
            ns[name] = getattr(self, name)
        return ns
