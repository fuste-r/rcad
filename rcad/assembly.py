"""Assemblies: components and joints.

- ⊕ Component… puts another rCad project (its finished model) or a STEP, IGES, BREP or STL file into
  this one as bodies of their own, never joined to what they touch. Its bodies are kept in the
  project, so it opens without the file; ⟳ Update components reads the files again. A component is a
  step placed (moved and turned) in the settings bar or with the arrows and rings on it, and its
  bodies are named after it in the Items panel.
- ⚙ Joint joins the selected body to another: Hinge turns it about a construction axis, Slider slides
  it along one, Cylindrical does both, Fixed only holds it on. A body that hangs on another moves
  with it when a later joint moves that one; joints can be added in any order.
- A hinge or slider can have limits (Turns or Slides "-90 to 90"): it won't go past them, and
  dragging stops there.
- ⧉ Mate puts a flat face of one body onto a flat face of another, face to face or flush, a gap
  apart and turned about the face's normal; or lines up a round face or edge (or a straight edge) of
  one body with one of another, a pin in a hole, slid along and turned about that axis. The body
  then hangs on the other.
- ⚠ Interference lists the bodies that overlap, and how much, and selects them.
- 💥 Explode spreads the bodies out from the middle of the model (or only along X, Y or Z) to see how
  it goes together; display only (the model and its exports don't change), and everything can still
  be picked. It is kept with the project, and a drawing sheet can show it.
"""
from __future__ import annotations

import os

import numpy as np
from build123d import Face
from PySide6.QtWidgets import QFileDialog, QMessageBox

from . import drive, imports, library, refs
from .kernel import COUPLINGS, EXPLODE_ALONG, JOINTS, Document, Feature, build_mesh, exploded_shape, interference
from .model_tools import ModelTools
from .tool_bar import Choice, Number, Words

FILTER = "Parts (*.rcad *.step *.stp *.iges *.igs *.brep *.brp *.stl *.3mf);;rCad projects (*.rcad);;All files (*)"
GAP = 10.0  # mm between the model and a new component beside it


def read_component(path: str) -> dict:
    """A component step's `imported` settings from a file: an rCad project's finished model, or the
    bodies of a STEP, IGES, BREP, STL or 3MF file. Raises ValueError when it has no bodies."""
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
        imports.take_notes(data)
    data["path"] = os.path.abspath(path)
    return data


def limits_text(lo, hi) -> str:
    return "" if lo is None and hi is None else f"{'' if lo is None else f'{lo:g}'} to {'' if hi is None else f'{hi:g}'}"


def parse_limits(text: str) -> tuple:
    """"-90 to 90" (or "-90..90", "0 to", "to 50") -> (lo, hi), either None for no limit; "" -> (None,
    None). Raises ValueError for anything else."""
    t = text.strip().replace("..", " to ")
    if not t:
        return None, None
    if " to " not in f" {t} ":
        raise ValueError("limits are two numbers: from to to (e.g. -90 to 90)")
    a, _sep, b = f" {t} ".partition(" to ")
    lo = float(a) if a.strip() else None
    hi = float(b) if b.strip() else None
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("the first limit must be the lower one")
    return lo, hi


EXPLODE_STEP = 0.1


class Assembly:
    """Components, joints, mates, the exploded view and the interference check of one main window
    (`win.assembly`); it reaches the window (its document, view, settings bar) through `win`."""

    def __init__(self, win):
        self.win = win

    # -- components
    def insert_component(self, path: str | None = None) -> bool:
        if path is None:
            folder = os.path.dirname(self.win.path) if getattr(self.win, "path", None) else ""
            path, _ = QFileDialog.getOpenFileName(self.win, "Insert component", folder, FILTER)
            if not path:
                return False
        try:
            data = read_component(path)
        except ValueError as e:
            QMessageBox.warning(self.win, "Insert component", str(e))
            return False
        f = Feature("component", os.path.splitext(data["name"])[0], imported=data)
        part = self.win.doc.part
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
                 Choice("rot_axis", "About", ModelTools.ROT_AXES, f.rot_axis if f.rot_axis in ("x", "y", "z") else "z")]

        spec = (f.imported or {}).get("library")
        if spec:  # a standard part: its size and length too
            kind = spec["kind"]
            items[:0] = [Choice("size", "Size", [(n, n) for n in library.sizes(kind)], spec["size"], menu=True)]
            if library.lengths(kind, spec["size"]):
                items[1:1] = [Number("length", "Length", spec["length"], lo=0.5, hi=1000.0)]
            if kind in library.THREADED:
                items.append(Choice("threads", "Threads", [("off", "Off"), ("on", "On")],
                                    "on" if spec.get("threads") else "off"))

        def apply(f, v):
            f.offset = (v["x"], v["y"], v["z"])
            f.angle, f.rot_axis = v["angle"], v["rot_axis"]
            if spec:
                old = f.imported["library"]
                new = library.new_part(old["kind"], v["size"], v.get("length", old["length"]),
                                       v.get("threads", "off") == "on")
                new.update({k: old[k] for k in ("at", "dir", "also", "lift") if k in old})
                if new != old:
                    f.imported = library.component_data(new)
                    if f.name.startswith(library.describe(old)):  # (keeping a pattern's ×4)
                        f.name = library.describe(new) + f.name[len(library.describe(old)):]

        def done(f):
            self._name_component_bodies(f)

        self.win._begin_session(title, items, f, new, apply, done)
        try:
            middle = np.asarray(tuple(imports.unpack(f.imported["brep"]).center()), float)
        except Exception:
            middle = np.zeros(3)
        self.win.gimbal_for(f, "component", middle=middle)

    def _component_bodies(self, f: Feature) -> list[int]:
        """The bodies step f (a component) made, as they are in the model now."""
        i = next((k for k, g in enumerate(self.win.doc.features) if g is f), None)
        if i is None or i in self.win.doc.errors or self.win.doc.part is None:
            return []
        before = self.win.doc.step_shapes(i)[0]
        made = self.win.doc._shapes[i] if i < len(self.win.doc._shapes) else None
        if made is None:
            return []
        n = len(made.solids()) - (len(before.solids()) if before is not None else 0)
        new = made.solids()[-n:] if n > 0 else []
        solids = self.win.doc.part.solids()
        scale = max(float(self.win.doc.part.bounding_box().diagonal), 1e-6)
        out = []
        for s in new:
            b = self.win.doc._find_body(solids, refs.body_signature(s), scale)
            if b is not None:
                out.append(b)
        return out

    def _name_component_bodies(self, f: Feature):
        bodies = self._component_bodies(f)
        looks = self.win.doc.body_looks()
        for k, b in enumerate(bodies):
            if not looks.get(b, {}).get("name"):
                self.win.doc.set_look(b, name=f.name if len(bodies) == 1 else f"{f.name} {k + 1}")
        self.win.refresh_items()

    def update_components(self) -> list[str]:
        """Read each component's file again; returns what happened to each (and says so)."""
        notes, changed = [], False
        for f in self.win.doc.features:
            if f.kind != "component" or not f.imported or f.imported.get("format") == "library":
                continue  # (a standard part has no file: it is made from its settings)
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
                self.win._push_undo()
            f.imported, f.version, changed = data, f.version + 1, True
            notes.append(f"{f.name}: updated")
        if changed:
            self.win.rebuild()
            self.win.mark_dirty()
        if not notes:
            notes = ["There are no components (⊕ Component… puts one in)."]
        self.win.statusBar().showMessage("; ".join(notes), 8000)
        return notes

    # -- joints
    def body_names(self) -> list[tuple[str, str]]:
        """(body index as text, name) of the model's bodies."""
        solids = self.win.doc.part.solids() if self.win.doc.part is not None else []
        looks = self.win.doc.body_looks()
        return [(str(b), looks.get(b, {}).get("name") or f"Body {b + 1}") for b in range(len(solids))]

    def add_joint(self):
        """Join the selected body to another: it turns or slides on a construction axis, and moves with
        the body it hangs on."""
        bodies = self.win._selected_bodies()
        if not bodies or len(bodies) != 1:
            QMessageBox.information(self.win, "Joint", "Select the body that moves (double-click it).")
            return
        b = bodies[0]
        solids = self.win.doc.part.solids()
        if len(solids) < 2:
            QMessageBox.information(self.win, "Joint", "A joint joins two bodies: put in another (⊕ Component…).")
            return
        axes = self.win.axis_steps(self.win.doc.applied)
        others = [k for k in range(len(solids)) if k != b]
        hangs = dict(self.win.doc.hangs())
        parent = hangs.get(b, others[0])
        f = Feature("joint", ref_sigs=[refs.body_signature(solids[b])],
                    joint={"type": "hinge" if axes else "fixed", "parent": refs.body_signature(solids[parent])},
                    datum_ref=axes[-1][0] if axes else -1)
        self.win._clear_model_selection()
        self._joint_session(f, "Joint", new=True)
        if not axes:
            self.win.statusBar().showMessage("No construction axis yet, so only a fixed joint: make one with ⟋ Axis "
                                         "(of a round face, along an edge) to turn or slide on it.", 8000)

    def _joint_session(self, f: Feature, title: str, new: bool):
        """Its kind, the axis, how far it turns and slides, and the body it hangs on."""
        pos = self.win._step_position(f, new)
        axes = [(f"ref:{i}", name) for i, name in self.win.axis_steps(pos)]
        before = self.win.doc.step_shapes(pos)[0] if not new else self.win.doc.part
        solids = before.solids() if before is not None else []
        scale = max(float(before.bounding_box().diagonal), 1e-6) if before is not None else 1.0
        me = self.win.doc._find_body(solids, f.ref_sigs[0], scale) if solids else None
        names = dict(self.body_names())
        bodies = [(str(k), names.get(str(k), f"Body {k + 1}")) for k in range(len(solids)) if k != me]
        parent = self.win.doc._find_body(solids, f.joint["parent"], scale) if f.joint.get("parent") and solids else None
        kinds = [(k, v) for k, v in JOINTS.items() if k != "mate" and (k == "fixed" or axes)]
        items = [Choice("type", "Joint", kinds, f.joint.get("type", "fixed"))]
        if axes:
            items.append(Choice("axis", "On", axes, f"ref:{f.datum_ref}" if f.datum_ref >= 0 else axes[-1][0],
                                menu=len(axes) > 3))
        items += [Number("angle", "Turn", f.angle, "angle", lo=-3600.0, hi=3600.0),
                  Number("slide", "Slide", f.value, lo=-1e5, hi=1e5),
                  Choice("parent", "Hangs on", [("", "Nothing")] + bodies,
                         str(parent) if parent is not None else "", menu=len(bodies) > 2),
                  Words("turns", "Turns", limits_text(f.joint.get("lo_angle"), f.joint.get("hi_angle")), 90),
                  Words("slides", "Slides", limits_text(f.joint.get("lo_value"), f.joint.get("hi_value")), 90)]
        # coupled to a joint before it: gears, a rack and pinion; or a screw
        doc = self.win.doc
        leaders = [(str(k), doc.features[k].name or f"{JOINTS[doc.features[k].joint['type']]} (step {k})")
                   for k in range(min(pos, len(doc.features))) if doc.features[k] is not f
                   and doc.features[k].kind == "joint" and (doc.features[k].joint or {}).get("type") in drive.DOFS]
        follows = f.joint.get("follows")
        items += [Choice("couple", "Moves", [("", "By itself")] + list(COUPLINGS.items()), f.joint.get("couple") or ""),
                  Choice("follows", "With", leaders or [("", "—")],
                         str(follows) if isinstance(follows, int) and str(follows) in dict(leaders)
                         else (leaders[-1][0] if leaders else ""), menu=len(leaders) > 2),
                  Number("ratio", "Ratio", float(f.joint.get("ratio", 1.0)), "ratio", lo=-1e4, hi=1e4)]

        def apply(f, v):
            f.joint = {**(f.joint or {}), "type": v["type"]}
            f.angle, f.value = v["angle"], v["slide"]
            if "axis" in v:
                f.datum_ref = int(v["axis"][4:])
            k = v["parent"]
            f.joint["parent"] = refs.body_signature(solids[int(k)]) if k and int(k) < len(solids) else None
            for key, what in (("turns", "angle"), ("slides", "value")):
                try:
                    f.joint[f"lo_{what}"], f.joint[f"hi_{what}"] = parse_limits(v[key])
                except ValueError:
                    pass  # (validate says what is wrong)
            couple = v.get("couple") or None
            for key in ("couple", "follows", "ratio"):
                f.joint.pop(key, None)
            if couple:
                f.joint["couple"], f.joint["ratio"] = couple, float(v["ratio"])
                if couple != "screw" and v.get("follows"):
                    f.joint["follows"] = int(v["follows"])
            bar = self.win.tool_bar  # (what follows from the coupling isn't typed)
            gone = drive.derived(f)
            bar.show_item("angle", v["type"] in ("hinge", "cylindrical") and "turn" not in gone)
            bar.show_item("slide", v["type"] in ("slider", "cylindrical") and "slide" not in gone)
            bar.show_item("couple", v["type"] != "fixed")
            bar.show_item("follows", bool(couple) and couple != "screw")
            bar.show_item("ratio", bool(couple))
            g = self.win._gimbal
            if g is not None and g["feature"] is f:
                g["frame"] = self._joint_frame(f, solids, me)

        def validate(v):
            if v["type"] != "fixed" and "axis" not in v:
                return "Make a construction axis to turn or slide on"
            couple = v.get("couple")
            if couple and v["type"] == "fixed":
                return "A fixed joint doesn't move with another"
            if couple == "screw" and v["type"] != "cylindrical":
                return "A screw is a cylindrical joint: it turns and slides"
            if couple in ("gear", "rack") and not leaders:
                return "There is no joint before this one to move with"
            if couple == "rack" and abs(v["ratio"]) < 1e-9:
                return "Ratio: how far the rack goes for one turn (mm), not 0"
            for key in ("turns", "slides"):
                try:
                    parse_limits(v[key])
                except ValueError as e:
                    return f"{key.title()}: {e}"
            return None

        self.win._begin_session(title, items, f, new, apply, validate=validate)
        self.win.gimbal_for(f, "joint", frame=self._joint_frame(f, solids, me))

    def _joint_frame(self, f: Feature, solids, me) -> tuple | None:
        """(point on the axis nearest the body's middle, axis direction) for the joint's handles."""
        if f.joint.get("type", "fixed") == "fixed" or f.datum_ref < 0:
            return None
        try:
            p, a = self.win.doc.joint_axis(f)
        except ValueError:
            return None
        c = np.asarray(tuple(solids[me].center()), float) if me is not None else p
        return p + a * float((c - p) @ a), a

    # -- mates
    def _mate_picks(self) -> list[tuple]:
        """The selected faces and edges as (shape, body)."""
        m = self.win.doc.mesh
        if m is None:
            return []
        v = self.win.view
        faces = sorted(k for k in v.sel_faces if 0 <= k < len(m._face_shapes))
        edges = sorted(k for k in v.sel_edges if 0 <= k < len(m._edge_shapes) and k < len(m.edge_body))
        return [(m._face_shapes[k], m.face_body[k]) for k in faces] + [(m._edge_shapes[k], m.edge_body[k])
                                                                         for k in edges]

    def mate_kind(self) -> str | None:
        """"face" when two flat faces on two bodies are selected, "axis" for two round faces or edges
        (straight or round) on two bodies, else None."""
        picks = self._mate_picks()
        if len(picks) != 2 or picks[0][1] == picks[1][1]:
            return None
        if all(isinstance(g, Face) and g.geom_type.name == "PLANE" for g, _b in picks):
            return "face"
        try:
            for g, _b in picks:
                Document.mate_axis_of(g)
        except ValueError:
            return None
        return "axis"

    def mate_faces(self):
        """⧉ Mate: put the body of the first selected flat face onto the second (of another body), or line
        up a round face or edge of one body with one of another (a pin in a hole)."""
        kind = self.mate_kind()
        if kind is None:
            QMessageBox.information(self.win, "Mate", "Select two flat faces on two bodies (one goes onto the other), "
                                                  "or two round faces or edges on two bodies (a pin in a hole).")
            return
        (a, ba), (b, bb) = self._mate_picks()
        solids = self.win.doc.part.solids()
        topo = refs.Topology(self.win.doc.part)
        if solids[ba].volume > solids[bb].volume:  # the smaller one moves at first
            (a, ba), (b, bb) = (b, bb), (a, ba)

        def sig(g):
            return refs.face_signature(topo, g) if isinstance(g, Face) else refs.edge_signature(topo, g)

        joint = {"type": "mate", "facing": "against"}
        if kind == "axis":  # pointing whichever way needs the least turn
            n1, n2 = Document.mate_axis_of(a)[1], Document.mate_axis_of(b)[1]
            joint = {"type": "mate", "on": "axis", "facing": "same" if n1 @ n2 >= 0 else "opposite"}
        f = Feature("joint", ref_sigs=[refs.body_signature(solids[ba]), sig(a), sig(b)], joint=joint)
        self.win._clear_model_selection()
        self._mate_session(f, "Mate", new=True)

    mate = mate_faces

    def _mate_session(self, f: Feature, title: str, new: bool):
        """Which body moves, which way it faces (face to face or flush; an axis the same way or turned
        round), how far apart (along the axis), and a turn about the normal (the axis)."""
        first = list(f.ref_sigs)
        on_axis = f.joint.get("on") == "axis"
        pos = self.win._step_position(f, new)
        before = self.win.doc.step_shapes(pos)[0] if not new else self.win.doc.part
        topo = refs.Topology(before)
        try:
            found = [refs.resolve_edge(topo, sig) if sig.get("kind") == "edge" else refs.resolve_any_face(topo, sig)
                     for sig in first[1:3]]
            bodies = [Document._body_holding(before, g) for g in found]
            names = dict(self.body_names())
            moves = [("0", names.get(str(bodies[0]), "Body")), ("1", names.get(str(bodies[1]), "Body"))]
        except Exception:
            found, bodies, moves = None, None, [("0", "This body")]
        if on_axis:
            facing = Choice("facing", "Points", [("same", "The same way"), ("opposite", "Turned round")],
                            f.joint.get("facing", "same"))
        else:
            facing = Choice("facing", "Faces", [("against", "Face to face"), ("flush", "Flush")],
                            f.joint.get("facing", "against"))
        items = [Choice("which", "Moves", moves, "0"), facing,
                 Number("gap", "Along" if on_axis else "Gap", f.value, lo=-1e5, hi=1e5),
                 Number("angle", "Turn", f.angle, "angle", lo=-360.0, hi=360.0)]

        def apply(f, v):
            f.joint = {**f.joint, "facing": v["facing"]}
            f.value, f.angle = v["gap"], v["angle"]
            if v["which"] == "1" and found is not None:
                solids = before.solids()
                f.ref_sigs = [refs.body_signature(solids[bodies[1]]), first[2], first[1]]
            else:
                f.ref_sigs = list(first)
            f.joint["parent"] = None  # (the other one's body: found when it is built)

        self.win._begin_session(title, items, f, new, apply)

    # -- exploded view (kept with the project: doc.exploded, doc.explode_along)
    @property
    def exploded(self) -> float:
        doc = getattr(self.win, "doc", None)
        return doc.exploded if doc is not None else 0.0

    @exploded.setter
    def exploded(self, spread: float):
        self.win.doc.exploded = float(spread)

    def exploded_mesh(self, spread: float, along: str | None = None):
        """The model's mesh with each body moved out from the middle of them all by `spread` times its
        distance from it, or only along X, Y or Z (the faces and edges keep their numbers, so picking
        works as usual)."""
        part = self.win.doc.part
        if part is None or spread <= 0 or len(part.solids()) < 2:
            return self.win.doc.mesh
        return build_mesh(exploded_shape(part, spread, along or self.win.doc.explode_along))

    def _show_exploded(self):
        self.win.view.set_mesh(self.exploded_mesh(self.exploded) if self.exploded else self.win.doc.mesh)
        self.win.refresh_looks()

    def explode(self):
        """💥 Explode: spread the bodies out (display only; kept with the project and shown on drawing
        sheets that ask for it); ✓ keeps it so, ✕ or Esc puts back how it was."""
        if self.win.mode != "model" or self.win.doc.part is None or len(self.win.doc.part.solids()) < 2:
            self.win.statusBar().showMessage("Exploding needs two or more bodies.", 4000)
            return
        self.win._settle_session()
        was = (self.win.doc.exploded, self.win.doc.explode_along)
        cache = {}

        def preview(values):
            k = round(values["spread"], 3)
            if k < 0:
                return "Spread can't be less than 0"
            key = (k, values["along"])
            if key not in cache:
                cache.clear()
                cache[key] = self.exploded_mesh(*key)
            self.win.doc.exploded, self.win.doc.explode_along = key
            self.win.view.set_mesh(cache[key])
            self.win.refresh_looks()
            return None

        def restore():
            self.win.doc.exploded, self.win.doc.explode_along = was
            self._show_exploded()

        def done():
            if (self.win.doc.exploded, self.win.doc.explode_along) != was:
                self.win.mark_dirty()
            self.win.statusBar().showMessage("Exploded (kept with the project): 💥 Explode again to change it, Esc "
                                         "with nothing selected to put it back together.", 5000)

        self.win._open_session("Explode", [Number("spread", "Spread", self.exploded or 0.5, "ratio", lo=0.0, hi=10.0),
                                       Choice("along", "Along", list(EXPLODE_ALONG.items()), self.win.doc.explode_along)],
                           preview, lambda: None, restore, done)

    def unexplode(self) -> bool:
        if not self.exploded:
            return False
        self.exploded = 0.0
        self._show_exploded()
        self.win.mark_dirty()
        return True

    # -- interference
    def check_interference(self) -> list[tuple[int, int, float]]:
        """Which bodies overlap (and by how much): said in a message, and the bodies are selected."""
        found = interference(self.win.doc.part)
        names = dict(self.body_names())
        if not found:
            QMessageBox.information(self.win, "Interference", "No bodies overlap." if self.win.doc.part is not None
                                    and len(self.win.doc.part.solids()) > 1 else "There's only one body.")
            return found
        inch = getattr(self.win.unit, "name", "mm") == "in"
        lines = [f"{names[str(i)]} and {names[str(k)]}: "
                 + (f"{v / 25.4 ** 3:.4g} in³" if inch else f"{v:.4g} mm³") for i, k, v in found]
        self.win._clear_model_selection()
        self.win.view.sel_faces = set().union(*(self.win._body_faces(b) for i, k, _v in found for b in (i, k)))
        self.win.view.update()
        self.win._refresh_quick()
        QMessageBox.information(self.win, "Interference", "These overlap:\n" + "\n".join(lines))
        return found
