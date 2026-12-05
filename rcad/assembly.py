"""Assemblies: components and joints.

- ⊕ Component… puts another rCad project (its finished model) or a STEP, IGES, BREP or STL file into
  this one as bodies of their own, never joined to what they touch. Its bodies are kept in the
  project, so it opens without the file; ⟳ Update components reads the files again. A component is a
  step placed (moved and turned) in the settings bar or with the arrows and rings on it, and its
  bodies are named after it in the Items panel.
- ⚙ Joint joins the selected body to another: Hinge turns it about a construction axis, Slider slides
  it along one, Cylindrical does both, Fixed only holds it on. A body that hangs on another moves
  with it when a later joint moves that one; joints can be added in any order.
- ⚠ Interference lists the bodies that overlap, and how much, and selects them.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from . import imports, refs
from .kernel import JOINTS, Document, Feature, interference
from .tool_bar import Choice, Number

FILTER = "Parts (*.rcad *.step *.stp *.iges *.igs *.brep *.brp *.stl);;rCad projects (*.rcad);;All files (*)"
GAP = 10.0  # mm between the model and a new component beside it


def read_component(path: str) -> dict:
    """A component step's `imported` settings from a file: an rCad project's finished model, or the
    bodies of a STEP, IGES, BREP or STL file. Raises ValueError when it has no bodies."""
    base = os.path.basename(path)
    if os.path.splitext(path)[1].lower() == ".rcad":
        try:
            doc = Document.load(path)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f"{base} couldn't be opened ({e})") from e
        if doc.part is None or not doc.part.solids():
            raise ValueError(f"{base} has no bodies yet")
        solids = doc.part.solids()
        from build123d import Compound
        body = solids[0] if len(solids) == 1 else Compound(solids)
        data = {"name": base, "format": "rcad", "bodies": len(solids), "brep": imports.pack(body)}
    else:
        data = imports.read(path)
    data["path"] = os.path.abspath(path)
    return data


class AssemblyMixin:
    """Mixed into MainWindow."""

    # -- components
    def insert_component(self, path: str | None = None) -> bool:
        if path is None:
            folder = os.path.dirname(self.path) if getattr(self, "path", None) else ""
            path, _ = QFileDialog.getOpenFileName(self, "Insert component", folder, FILTER)
            if not path:
                return False
        try:
            data = read_component(path)
        except ValueError as e:
            QMessageBox.warning(self, "Insert component", str(e))
            return False
        f = Feature("component", os.path.splitext(data["name"])[0], imported=data)
        part = self.doc.part
        if part is not None:  # beside the model, not inside it
            here, it = part.bounding_box(), imports.unpack(data["brep"]).bounding_box()
            f.offset = (round(here.max.X + GAP - it.min.X, 3), 0.0, 0.0)
        self._component_session(f, "Component", new=True)
        return True

    def _component_session(self, f: Feature, title: str, new: bool):
        """Where the component goes (X, Y, Z) and how it is turned (about its own middle)."""
        dx, dy, dz = f.offset
        items = [Number("x", "X", dx, lo=-1e5, hi=1e5), Number("y", "Y", dy, lo=-1e5, hi=1e5),
                 Number("z", "Z", dz, lo=-1e5, hi=1e5),
                 Number("angle", "Turn", f.angle, "angle", lo=-360.0, hi=360.0),
                 Choice("rot_axis", "About", self.ROT_AXES, f.rot_axis if f.rot_axis in ("x", "y", "z") else "z")]

        def apply(f, v):
            f.offset = (v["x"], v["y"], v["z"])
            f.angle, f.rot_axis = v["angle"], v["rot_axis"]

        def done(f):
            self._name_component_bodies(f)

        self._begin_session(title, items, f, new, apply, done)
        try:
            middle = np.asarray(tuple(imports.unpack(f.imported["brep"]).center()), float)
        except Exception:
            middle = np.zeros(3)
        self.gimbal_for(f, "component", middle=middle)

    def _component_bodies(self, f: Feature) -> list[int]:
        """The bodies step f (a component) made, as they are in the model now."""
        i = next((k for k, g in enumerate(self.doc.features) if g is f), None)
        if i is None or i in self.doc.errors or self.doc.part is None:
            return []
        before = self.doc.step_shapes(i)[0]
        made = self.doc._shapes[i] if i < len(self.doc._shapes) else None
        if made is None:
            return []
        n = len(made.solids()) - (len(before.solids()) if before is not None else 0)
        new = made.solids()[-n:] if n > 0 else []
        solids = self.doc.part.solids()
        scale = max(float(self.doc.part.bounding_box().diagonal), 1e-6)
        out = []
        for s in new:
            b = self.doc._find_body(solids, refs.body_signature(s), scale)
            if b is not None:
                out.append(b)
        return out

    def _name_component_bodies(self, f: Feature):
        bodies = self._component_bodies(f)
        looks = self.doc.body_looks()
        for k, b in enumerate(bodies):
            if not looks.get(b, {}).get("name"):
                self.doc.set_look(b, name=f.name if len(bodies) == 1 else f"{f.name} {k + 1}")
        self.refresh_items()

    def update_components(self) -> list[str]:
        """Read each component's file again; returns what happened to each (and says so)."""
        notes, changed = [], False
        for f in self.doc.features:
            if f.kind != "component" or not f.imported:
                continue
            path = f.imported.get("path")
            if not path or not os.path.exists(path):
                notes.append(f"{f.name}: its file is gone ({path or 'not known'}); kept as it was")
                continue
            try:
                data = read_component(path)
            except ValueError as e:
                notes.append(f"{f.name}: {e}")
                continue
            if data["brep"] == f.imported.get("brep"):
                notes.append(f"{f.name}: up to date")
                continue
            if not changed:
                self._push_undo()
            f.imported, f.version, changed = data, f.version + 1, True
            notes.append(f"{f.name}: updated")
        if changed:
            self.rebuild()
            self.mark_dirty()
        if not notes:
            notes = ["There are no components (⊕ Component… puts one in)."]
        self.statusBar().showMessage("; ".join(notes), 8000)
        return notes

    # -- joints
    def body_names(self) -> list[tuple[str, str]]:
        """(body index as text, name) of the model's bodies."""
        solids = self.doc.part.solids() if self.doc.part is not None else []
        looks = self.doc.body_looks()
        return [(str(b), looks.get(b, {}).get("name") or f"Body {b + 1}") for b in range(len(solids))]

    def add_joint(self):
        """Join the selected body to another: it turns or slides on a construction axis, and moves with
        the body it hangs on."""
        bodies = self._selected_bodies()
        if not bodies or len(bodies) != 1:
            QMessageBox.information(self, "Joint", "Select the body that moves (double-click it).")
            return
        b = bodies[0]
        solids = self.doc.part.solids()
        if len(solids) < 2:
            QMessageBox.information(self, "Joint", "A joint joins two bodies: put in another (⊕ Component…).")
            return
        axes = self.axis_steps(self.doc.applied)
        others = [k for k in range(len(solids)) if k != b]
        hangs = dict(self.doc.hangs())
        parent = hangs.get(b, others[0])
        f = Feature("joint", ref_sigs=[refs.body_signature(solids[b])],
                    joint={"type": "hinge" if axes else "fixed", "parent": refs.body_signature(solids[parent])},
                    datum_ref=axes[-1][0] if axes else -1)
        self._clear_model_selection()
        self._joint_session(f, "Joint", new=True)
        if not axes:
            self.statusBar().showMessage("No construction axis yet, so only a fixed joint: make one with ⟋ Axis "
                                         "(of a round face, along an edge) to turn or slide on it.", 8000)

    def _joint_session(self, f: Feature, title: str, new: bool):
        """Its kind, the axis, how far it turns and slides, and the body it hangs on."""
        pos = self._step_position(f, new)
        axes = [(f"ref:{i}", name) for i, name in self.axis_steps(pos)]
        before = self.doc.step_shapes(pos)[0] if not new else self.doc.part
        solids = before.solids() if before is not None else []
        scale = max(float(before.bounding_box().diagonal), 1e-6) if before is not None else 1.0
        me = self.doc._find_body(solids, f.ref_sigs[0], scale) if solids else None
        names = dict(self.body_names())
        bodies = [(str(k), names.get(str(k), f"Body {k + 1}")) for k in range(len(solids)) if k != me]
        parent = self.doc._find_body(solids, f.joint["parent"], scale) if f.joint.get("parent") and solids else None
        kinds = [(k, v) for k, v in JOINTS.items() if k == "fixed" or axes]
        items = [Choice("type", "Joint", kinds, f.joint.get("type", "fixed"))]
        if axes:
            items.append(Choice("axis", "On", axes, f"ref:{f.datum_ref}" if f.datum_ref >= 0 else axes[-1][0],
                                menu=len(axes) > 3))
        items += [Number("angle", "Turn", f.angle, "angle", lo=-3600.0, hi=3600.0),
                  Number("slide", "Slide", f.value, lo=-1e5, hi=1e5),
                  Choice("parent", "Hangs on", [("", "Nothing")] + bodies,
                         str(parent) if parent is not None else "", menu=len(bodies) > 2)]

        def apply(f, v):
            f.joint = {**(f.joint or {}), "type": v["type"]}
            f.angle, f.value = v["angle"], v["slide"]
            if "axis" in v:
                f.datum_ref = int(v["axis"][4:])
            k = v["parent"]
            f.joint["parent"] = refs.body_signature(solids[int(k)]) if k and int(k) < len(solids) else None
            g = self._gimbal
            if g is not None and g["feature"] is f:
                g["frame"] = self._joint_frame(f, solids, me)

        def validate(v):
            if v["type"] != "fixed" and "axis" not in v:
                return "Make a construction axis to turn or slide on"
            return None

        self._begin_session(title, items, f, new, apply, validate=validate)
        self.gimbal_for(f, "joint", frame=self._joint_frame(f, solids, me))

    def _joint_frame(self, f: Feature, solids, me) -> tuple | None:
        """(point on the axis nearest the body's middle, axis direction) for the joint's handles."""
        if f.joint.get("type", "fixed") == "fixed" or f.datum_ref < 0:
            return None
        try:
            p, a = self.doc.joint_axis(f)
        except ValueError:
            return None
        c = np.asarray(tuple(solids[me].center()), float) if me is not None else p
        return p + a * float((c - p) @ a), a

    # -- interference
    def check_interference(self) -> list[tuple[int, int, float]]:
        """Which bodies overlap (and by how much): said in a message, and the bodies are selected."""
        found = interference(self.doc.part)
        names = dict(self.body_names())
        if not found:
            QMessageBox.information(self, "Interference", "No bodies overlap." if self.doc.part is not None
                                    and len(self.doc.part.solids()) > 1 else "There's only one body.")
            return found
        inch = getattr(self.unit, "name", "mm") == "in"
        lines = [f"{names[str(i)]} and {names[str(k)]}: "
                 + (f"{v / 25.4 ** 3:.4g} in³" if inch else f"{v:.4g} mm³") for i, k, v in found]
        self._clear_model_selection()
        self.view.sel_faces = set().union(*(self._body_faces(b) for i, k, _v in found for b in (i, k)))
        self.view.update()
        self._refresh_quick()
        QMessageBox.information(self, "Interference", "These overlap:\n" + "\n".join(lines))
        return found
