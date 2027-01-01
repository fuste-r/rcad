"""Modelling: extrude, revolve, sweep and loft from sketches (and by dragging regions), push/pull,
fillet and chamfer, moving and mirroring bodies."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt

from . import datum, holes, kernel, patterns, refs, ribs, threads, picks
from .kernel import MAX_TURNS, Document, Feature
from .sketch import Sketch
from .sketch import FONTS
from .tool_bar import Button, Choice, Number, Words


class ModelTools:
    """Modelling: extrude, revolve, sweep and loft from sketches (and by dragging regions), push/pull, fillet and chamfer, moving and mirroring bodies. The window's `model_tools`; it reaches the window through `win`."""

    def __init__(self, win):
        self.win = win

    def _sketch_on_plane(self, name: str):
        """Start a sketch on a reference plane (Top, Front or Right)."""
        self.win.view.sel_plane = None
        self.win.plane_combo.setCurrentText(datum.PLANES[name][0])
        self.win.new_sketch()

    def _on_planes_toggled(self, shown: bool):
        self.win.statusBar().showMessage("Reference planes shown (P hides them)" if shown
                                     else "Reference planes hidden (P shows them)", 4000)
        self.win._update_regions()
        self.win.refresh_items()

    def _sketch_on_selected_face(self):
        self.win.plane_combo.setCurrentText("Selected face")
        self.win.new_sketch()

    def _region_drag_target(self, x, y, on_arrow: bool):
        """What a left drag from (x, y) extrudes: the picked regions when it starts on one of them or
        on their arrow, else the region under the pointer (added to the picked ones of its sketch)."""
        feats = self.win.doc.features
        if self.win.mode != "model" or self.win._session is not None:
            return None
        if on_arrow:
            i = self.win.region_sketch
            if not (0 <= i < len(feats) and feats[i].kind == "sketch"):
                return None
            points = list(feats[i].sketch.selection)
        else:
            if self.win.view.sel_faces and self.win.view.pick_face(x, y) in self.win.view.sel_faces:
                return None  # a picked face drags as push/pull
            hit = self.win._pick_region(x, y)
            if hit is None:
                return None
            i, r, uv = hit
            sk = feats[i].sketch
            if self.win._picking_regions_of(i) or (i == self.win.region_sketch and r in sk.selected_regions()):
                points = list(sk.selection) + ([] if r in sk.selected_regions() else [tuple(uv)])
            else:
                points = [tuple(uv)]
        sk = feats[i].sketch
        by_region = {}
        for p in points:
            r = sk.region_at(*p)
            if r is not None:
                by_region.setdefault(r, [float(p[0]), float(p[1])])
        if not by_region:
            return None
        profiles = list(by_region.values())
        pl = sk.plane
        segments, corners = [], []
        for face in sk.profile_faces(profiles):
            for e in face.edges():
                n = 2 if e.geom_type.name == "LINE" else 48
                pts = [pl.to3d(q.X, q.Y) for q in (e.position_at(t) for t in np.linspace(0, 1, n))]
                segments += list(zip(pts[:-1], pts[1:]))
            corners += [pl.to3d(q.X, q.Y) for q in face.vertices()]
        tris = np.concatenate([sk.region_triangles(r) for r in by_region]).reshape(-1, 3)
        return {"sketch": i, "profiles": profiles, "center": tris.mean(axis=0),
                "normal": np.array(pl.normal, float), "segments": segments,
                "corners": corners}

    def on_region_extrude(self, dist: float, target: dict):
        """A sketch region was dragged: extrude the regions it carried by the dragged distance."""
        self.win._value_feature = None
        if abs(dist) < 0.01:
            self.win.view.dismiss_value_box()
            return
        self.win._settle_session()
        i = target["sketch"]
        feats = self.win.doc.features
        if not (0 <= i < len(feats) and feats[i].kind == "sketch"):
            self.win.view.dismiss_value_box()
            return
        profiles = [list(p) for p in target["profiles"]]
        op, before = self.win.doc.drag_operation(i, float(dist), profiles), self.win.doc.part
        had_model = self.win.doc.part is not None and bool(self.win.doc.part.solids())
        feature = Feature("extrude", sketch_ref=i, value=float(dist), cut=op == "cut", new_body=op == "new",
                          profiles=profiles)
        if self.win.commit(feature):
            self.win._value_feature = feature
            self.win._last_extrude = float(dist)
            feats[i].sketch.selection = []  # the regions are inside the new body now
            self.win._update_regions()
            if had_model:  # (the first body has nothing to add to or cut)
                self.win.view.extrude_op = op  # Add · Cut · New body beside the size, to change it
                self.win.view.update()
            self._say_slivers("Cut" if op == "cut" else "Extrude", before)
            what = {"add": "added to the model", "cut": "cut from the model", "new": "a new body"}[op]
            self.win.statusBar().showMessage(f"Extruded {self.win.unit.fmt(abs(dist))}: {what}. Type a size, or pick "
                                         "Add, Cut or New body beside it.", 8000)
        else:
            self.win.view.dismiss_value_box()

    def _say_slivers(self, tool: str, before) -> None:
        """Point out a body as thin as a hair that a step has just left (its sketch stops short, or is a little
        askew): it can't be seen, and is in the way of what comes next."""
        win = self.win
        now = kernel.slivers(win.doc.part)
        if len(now) <= len(kernel.slivers(before)):
            return
        thick = kernel.thickness(win.doc.part.solids()[now[-1]])

        def show():
            now = kernel.slivers(win.doc.part)
            if now:
                win.selector._clear_model_selection()
                win.view.sel_faces.update(*(win._body_faces(b) for b in now))
                win._update_regions()
        win.picks.say(tool, f"This left a sliver about {win.unit.fmt(max(thick, 0.001))} thick: the sketch stops just short, or "
                      "isn't quite square to the part.", "Show it", show, stay=True)

    def on_region_arrow_click(self, target: dict):
        """A click on the regions' extrude arrow: extrude them by the last distance used."""
        dist = self.win._last_extrude
        c, n = np.asarray(target["center"], float), np.asarray(target["normal"], float)
        self.win.view._value_post = {"kind": "extrude", "base": c, "dir": n, "value": dist}
        self.on_region_extrude(dist, target)

    def set_extrude_operation(self, op: str):
        """Add, Cut or New body picked beside a dragged extrude's size."""
        f = self.win._value_feature
        if f is None or f.kind != "extrude" or not any(x is f for x in self.win.doc.features):
            self.win.view.dismiss_value_box()
            return
        before = (f.cut, f.new_body, f.auto)
        if before == (op == "cut", op == "new", False):
            return
        self.win._push_undo()
        f.cut, f.new_body, f.auto = op == "cut", op == "new", False
        f.version += 1
        self.win.rebuild()
        idx = next(k for k, x in enumerate(self.win.doc.features) if x is f)
        if idx in self.win.doc.errors:
            msg = self.win.doc.errors[idx]
            f.cut, f.new_body, f.auto = before
            f.version += 1
            self.win._undo.pop()
            self.win.rebuild()
            self.win.view.extrude_op = "cut" if f.cut else "new" if f.new_body else "add"
            self.win.view.update()
            self.win.picks.tell("Put back as it was", msg)
            return
        self.win.view.extrude_op = op
        self.win.view.update()

    def on_wheel_adjust(self, x, y, delta, mods):
        edge = self.win.view.hover_edge
        if edge is None and self.win.view.sel_edges:
            edge = sorted(self.win.view.sel_edges)[0]
        feat_i = self.win._feature_for_edge(edge)
        if feat_i is None:
            row = self.win._current_step()
            if row is not None and self.win.doc.features[row].kind in ("fillet", "chamfer"):
                feat_i = row
            else:
                candidates = [i for i, f in enumerate(self.win.doc.features) if f.kind in ("fillet", "chamfer")]
                feat_i = candidates[-1] if candidates else None
        if feat_i is None:
            return
        self.win._push_undo()
        f = self.win.doc.features[feat_i]
        step = 0.5 if not (mods & Qt.ShiftModifier) else 0.1
        f.value = max(1e-4, f.value + (delta / 120.0) * step)
        f.version += 1
        self.win.rebuild()
        self.win.statusBar().showMessage(f"{f.kind.title()} {self.win.unit.fmt(f.value)}", 2000)

    def _sketch_for_extrude(self) -> int | None:
        feats = self.win.doc.features
        if 0 <= self.win.region_sketch < len(feats) and feats[self.win.region_sketch].kind == "sketch" \
                and feats[self.win.region_sketch].sketch.selected_regions():
            return self.win.region_sketch
        row = self.win._current_step()
        if row is not None and feats[row].kind == "sketch":
            return row
        idx = [i for i, f in enumerate(feats) if f.kind == "sketch"]
        return idx[-1] if idx else None

    def extrude(self, cut: bool = False):
        """Extrude the picked regions, or the selected (or last) sketch; `cut`: taken away from the model."""
        name = "Cut" if cut else "Extrude"
        if cut and (self.win.doc.part is None or not self.win.doc.part.solids()):
            self.win.picks.say(name, "There is nothing to cut yet: extrude a shape first.", "Extrude", self.extrude)
            return
        i = self._sketch_to_cut() if cut else self._sketch_for_extrude()
        if i is None:
            if cut:
                self.win.picks.say(name, "Draw the shape to cut away first (select a face to draw on it).",
                                   "Sketch", self.win.shortcut_sketch)
            else:
                self.win.picks.say(name, "Draw a closed shape in a sketch first.", "Sketch", self.win.shortcut_sketch)
            return
        sk = self.win.doc.features[i].sketch
        if len(sk.separate_shapes()) > 1 and not sk.selected_regions():
            self.win.enter_sketch(i)
            self.win.statusBar().showMessage(f"Click the regions to {name.lower()} (Ctrl+click for several), then press "
                                         f"{name}. With nothing highlighted, every region is used.", 15000)
            return
        self._extrude_sketch(i, cut)

    def extrude_cut(self):
        """Cut: an extrude that takes its shape away from the bodies."""
        self.extrude(cut=True)

    def _sketch_to_cut(self) -> int | None:
        """The sketch Cut uses: the picked regions' or the selected one; else the last that nothing is made
        from yet (not the outline of the part itself)."""
        i, feats = self._sketch_for_extrude(), self.win.doc.features
        row = self.win._current_step()
        if i is None or i == row or (i == self.win.region_sketch and feats[i].sketch.selected_regions()):
            return i
        used = {r for k in range(len(feats)) for r in self.win.doc.uses(k)}
        free = [k for k, f in enumerate(feats) if f.kind == "sketch" and k not in used]
        return free[-1] if free else None

    def extrude_from_sketch(self, cut: bool = False):
        i = self.win.sketch_index
        self.win.finish_sketch()
        if cut and (self.win.doc.part is None or not self.win.doc.part.solids()):
            self.win.picks.say("Cut", "There is nothing to cut yet: extrude a shape first.", "Extrude",
                               lambda: self._extrude_sketch(i))
            return
        self._extrude_sketch(i, cut)

    def cut_from_sketch(self):
        self.extrude_from_sketch(cut=True)

    def _extrude_sketch(self, i: int, cut: bool = False):
        sk, name = self.win.doc.features[i].sketch, "Cut" if cut else "Extrude"
        if not sk.regions():
            self.win.picks.say(name, "The sketch has no closed shape: join its ends up first.",
                               "Edit sketch", lambda: self.win.enter_sketch(i))
            return
        chosen = sorted(sk.selected_regions())
        profiles = [list(next(p for p in sk.selection if sk.region_at(*p) == r)) for r in chosen] or None
        title = f"{name} {len(profiles)} region(s)" if profiles else name
        part, dist = self.win.doc.part, self.win._last_extrude
        f = Feature("extrude", sketch_ref=i, value=abs(dist) if cut else dist, cut=cut, auto=not cut, profiles=profiles)
        if cut:
            f.flip = self.win.doc.cut_flips(i, dist, profiles)
        self._keep_to_selected(f)
        self._extrude_session(f, title, new=True, show_mode=part is not None)

    # ---- tool settings bar sessions
    EXTRUDE_MODES = [("auto", "Auto"), ("add", "Add"), ("cut", "Cut"), ("new", "New body")]
    REVOLVE_AXES = [("u", "Sketch U axis"), ("v", "Sketch V axis")]
    ADD_CUT = [("add", "Add"), ("cut", "Cut")]
    REVOLVE_MODES = ADD_CUT + [("new", "New body")]

    CUT_ENDS = [("depth", "Distance"), ("through", "Through all")]

    def _extrude_session(self, f: Feature, title: str, new: bool, show_mode: bool = True):
        win = self.win
        before = win.doc.part_before(win._step_position(f, new))

        def flip():
            f.flip = not f.flip
            win._session_changed(win.tool_bar.values())

        items = [Number("distance", "Distance", f.value, lo=-1e5, hi=1e5),
                 Button("flip", "⇅ Flip", flip, "The other way from the sketch"),
                 Number("taper", "Taper", f.taper, "angle", lo=-Sketch.MAX_TAPER, hi=Sketch.MAX_TAPER)]
        if show_mode:
            items.insert(0, Choice("end", "Goes", self.CUT_ENDS, "through" if f.through else "depth"))
            items.append(Choice("mode", "Operation", self.EXTRUDE_MODES,
                                "new" if f.new_body else "auto" if f.auto else "cut" if f.cut else "add"))

        def apply(f, v):
            f.value, f.taper = v["distance"], v["taper"]
            mode = v.get("mode", "auto")
            f.auto, f.cut, f.new_body = mode == "auto", mode == "cut", mode == "new"
            f.through = f.cut and v.get("end") == "through"
            if show_mode:
                win.tool_bar.show_item("end", f.cut)
                win.tool_bar.show_item("distance", not f.through)

        def done(f):
            win._last_extrude = f.value
            self._say_slivers(title, before)

        win._begin_session(title, items, f, new, apply, done, review=self._cuts_something(f, before), scoped=True)

    def _cuts_something(self, f: Feature, before):
        """For a session's `review`: a cut that takes nothing away is said, not kept."""
        def review():
            if not f.cut or f.new_body or before is None:
                return None
            after = self.win.doc.step_shapes(self.win._step_position(f, False))[1]
            if after is not None and abs(kernel._volume(before) - kernel._volume(after)) >= 1e-6:
                return None
            return "Nothing to cut there" + ("" if f.kind != "extrude" else ": Flip it" if f.through
                                             else ": go further, or Flip it")
        return review

    def _keep_to_selected(self, f: Feature) -> None:
        """Bodies selected before the tool started are the only ones it joins or cuts."""
        part = self.win.doc.part
        solids, bodies = part.solids() if part is not None else [], self.win._selected_bodies() or []
        if 0 < len(bodies) < len(solids):
            f.ref_sigs = [refs.body_signature(solids[b]) for b in bodies]

    def _shape_session(self, title: str, items: list, f: Feature, new: bool, apply, validate=None):
        """The settings of a revolve, sweep or loft, with the bodies it joins or cuts."""
        if new:
            self._keep_to_selected(f)
        before = self.win.doc.part_before(self.win._step_position(f, new))
        self.win._begin_session(title, items, f, new, apply, validate=validate,
                                review=self._cuts_something(f, before), scoped=True)

    def _revolve_session(self, f: Feature, title: str, new: bool):
        steps = [(f"ref:{i}", name) for i, name in self.win.axis_steps(self.win._step_position(f, new))]
        items = [Number("angle", "Angle", f.value, "angle", lo=-360.0 * MAX_TURNS, hi=360.0 * MAX_TURNS),
                 Number("pitch", "Pitch", f.pitch, lo=-1e5, hi=1e5),  # travel per turn: past 360° it coils
                 Choice("axis", "Axis", self.REVOLVE_AXES + steps,
                        f"ref:{f.datum_ref}" if f.datum_ref >= 0 else f.axis),
                 Choice("mode", "Operation", self.REVOLVE_MODES,
                        "new" if f.new_body else "cut" if f.cut else "add")]

        def apply(f, v):
            f.value, f.cut, f.new_body = v["angle"], v["mode"] == "cut", v["mode"] == "new"
            f.pitch = v["pitch"]
            if v["axis"].startswith("ref:"):  # about a construction axis step
                f.datum_ref = int(v["axis"].split(":")[1])
            else:
                f.axis, f.datum_ref = v["axis"], -1

        self._shape_session(title, items, f, new, apply)

    MOVE_COPY = [("move", "Move"), ("copy", "Copy")]
    ROT_AXES = [("x", "X axis"), ("y", "Y axis"), ("z", "Z axis")]
    MIRROR_PLANES = [("YZ", "YZ plane"), ("XZ", "XZ plane"), ("XY", "XY plane")]

    def _bodies_and_face(self):
        """(bodies, face): the bodies whose every face is selected, and one more flat face selected
        with them (or None); (None, None) when the selection isn't that."""
        v, mesh = self.win.view, self.win.doc.mesh
        if mesh is None or not v.sel_faces or v.sel_edges or v.sel_verts or self.win.mode != "model":
            return None, None
        faces = {f for f in v.sel_faces if 0 <= f < len(mesh.faces)}
        bodies = [b for b in sorted({mesh.face_body[f] for f in faces}) if self.win._body_faces(b) <= faces]
        if not bodies:
            return None, None
        left = faces - set().union(*(self.win._body_faces(b) for b in bodies))
        if not left:
            return bodies, None
        if len(left) == 1 and mesh.faces[next(iter(left))].normal is not None:
            return bodies, next(iter(left))
        return None, None

    def _body_feature(self, kind: str) -> Feature | None:
        """A new move/mirror/split feature on the selected bodies (for mirror and split, with a flat
        face selected too: across that face's plane), or None (with a hint) if none are."""
        bodies, face = self._bodies_and_face()
        if kind == "combine" and bodies and (face is not None or len(bodies) < 2):
            self.win.picks.ask("Combine", "Click the bodies to combine", picks.TWO_BODIES, self.combine_bodies)
            return None
        if not bodies or (face is not None and kind == "move"):
            extra = "" if kind == "move" else " Select a flat face too to use its plane."
            what = {"move": "move", "mirror": "mirror", "split": "cut in two", "combine": "combine"}[kind]
            self.win.picks.ask(kind.title(), f"Click the bodies to {what}", picks.TWO_BODIES if kind == "combine" else picks.BODIES,
                               {"move": self.move_bodies, "mirror": self.mirror_bodies, "split": self.split_bodies,
                                "combine": self.combine_bodies}[kind])
            return None
        solids = self.win.doc.part.solids()
        sigs = [refs.body_signature(solids[b]) for b in bodies if b < len(solids)]
        if face is not None:
            sigs.append(refs.face_signature(refs.topology(self.win.doc.part), self.win.doc.mesh._face_shapes[face]))
        f = Feature(kind, ref_sigs=sigs, copy=kind == "mirror", plane="face" if face is not None else "YZ")
        self.win._clear_model_selection()  # the faces renumber as the bodies move
        self.win._update_regions()
        return f

    def move_bodies(self):
        f = self._body_feature("move")
        if f is not None:
            self._move_session(f, "Move", new=True)

    def mirror_bodies(self):
        f = self._body_feature("mirror")
        if f is not None:
            self._mirror_session(f, "Mirror", new=True)

    SPLIT_KEEP = [("both", "Both"), ("above", "Above"), ("below", "Below")]

    def split_bodies(self):
        """Cut the selected bodies in two along a plane: a flat face selected with them, the selected
        construction plane, or a world plane (at first through the bodies' middle)."""
        sel = self.win.plane_step(self.win.view.sel_plane)
        f = self._body_feature("split")
        if f is None:
            return
        if f.plane != "face":
            if sel is not None:
                f.plane, f.datum_ref = "ref", sel
            else:
                f.plane = "XY"
                f.value = self._bodies_middle(f, "XY")
        self._split_session(f, "Split", new=True)

    COMBINE_OPS = [("union", "Union"), ("subtract", "Subtract"), ("intersect", "Intersect")]

    def combine_bodies(self, op: str = "union"):
        """Union, subtract or intersect the selected bodies (subtract: from the largest at first)."""
        f = self._body_feature("combine")
        if f is None:
            return
        f.op, f.copy = op, False
        sigs = f.ref_sigs
        big = max(range(len(sigs)), key=lambda k: sigs[k]["volume"])
        f.ref_sigs = [sigs[big]] + sigs[:big] + sigs[big + 1:]
        self._combine_session(f, "Combine", new=True)

    def _combine_session(self, f: Feature, title: str, new: bool):
        def size(g):
            return " × ".join(f"{b - a:g}" for a, b in zip(np.round(g["min"], 3), np.round(g["max"], 3)))

        order = list(range(len(f.ref_sigs)))  # which first-shown body is at each place in ref_sigs
        bodies = [(str(k), f"Body {k + 1} ({size(g)})") for k, g in enumerate(f.ref_sigs)]
        items = [Choice("op", "Operation", self.COMBINE_OPS, f.op),
                 Choice("first", "From", bodies, "0"),
                 Choice("copy", "Keep", self.KEEP_TOOLS, "keep" if f.copy else "use")]

        def apply(f, v):
            f.op, f.copy = v["op"], v["copy"] == "keep"
            at = order.index(int(v["first"]))
            if at:  # this body first: the others are taken from it
                order.insert(0, order.pop(at))
                f.ref_sigs.insert(0, f.ref_sigs.pop(at))
            self.win.tool_bar.show_item("first", f.op == "subtract")
            self.win.tool_bar.show_item("copy", f.op != "union")

        self.win._begin_session(title, items, f, new, apply)

    KEEP_TOOLS = [("use", "Use up"), ("keep", "Keep")]

    @staticmethod
    def _bodies_middle(f: Feature, plane: str) -> float:
        """Where world plane `plane` halves f's bodies (their bounding boxes), along its normal."""
        boxes = [g for g in f.ref_sigs if g.get("kind") == "body"]
        if not boxes:
            return 0.0
        k = "xyz".index(Document.PLANE_NORMALS[plane])
        lo, hi = min(g["min"][k] for g in boxes), max(g["max"][k] for g in boxes)
        return float(round((lo + hi) / 2, 6))

    def _plane_choices(self, f: Feature, new: bool) -> list:
        """A mirror's or split's planes: the world planes, the plane steps before it, and the face
        picked with the bodies (if one was)."""
        face = [("face", "Picked face")] if any(g.get("kind") == "face" for g in f.ref_sigs) else []
        return face + self.MIRROR_PLANES + self.plane_steps(self.win._step_position(f, new))

    def _split_session(self, f: Feature, title: str, new: bool):
        items = [Choice("plane", "By", self._plane_choices(f, new), self._ref_choice(f.plane, f)),
                 Number("offset", "At", f.value, lo=-1e5, hi=1e5),
                 Choice("keep", "Keep", self.SPLIT_KEEP, f.keep)]

        def apply(f, v):
            plane = self._take_ref(f, v["plane"])
            if plane != f.plane and plane in Document.PLANE_NORMALS:  # another world plane: through the middle
                v["offset"] = self._bodies_middle(f, plane)
                field = self.win.tool_bar.fields["offset"]
                field.blockSignals(True)
                field.set_value(v["offset"])
                field.blockSignals(False)
            f.plane, f.value, f.keep = plane, v["offset"], v["keep"]
            self.win.tool_bar.show_item("offset", plane in Document.PLANE_NORMALS)

        self.win._begin_session(title, items, f, new, apply)

    @staticmethod
    def _ref_choice(value: str, f: Feature) -> str:
        """A choice's value as shown: a construction step is "ref:<step>"."""
        return f"ref:{f.datum_ref}" if value == "ref" else value

    @staticmethod
    def _take_ref(f: Feature, value: str) -> str:
        """Store a chosen "ref:<step>" in f.datum_ref; returns the value to keep ("ref" or as chosen)."""
        if value.startswith("ref:"):
            f.datum_ref = int(value.split(":")[1])
            return "ref"
        f.datum_ref = -1
        return value

    def plane_steps(self, before: int) -> list[tuple[str, str]]:
        """("ref:<step>", name) of the construction plane steps before position `before`."""
        return [(f"ref:{i}", g.name or f"Plane #{i}") for i, g in enumerate(self.win.doc.features[:before])
                if g.kind == "plane"]

    def _move_session(self, f: Feature, title: str, new: bool):
        dx, dy, dz = f.offset
        axes = self.ROT_AXES + [(f"ref:{i}", name) for i, name in self.win.axis_steps(self.win._step_position(f, new))]
        items = [Number("x", "X", dx, lo=-1e5, hi=1e5), Number("y", "Y", dy, lo=-1e5, hi=1e5),
                 Number("z", "Z", dz, lo=-1e5, hi=1e5),
                 Number("angle", "Rotate", f.angle, "angle", lo=-360.0, hi=360.0),
                 Choice("rot_axis", "About", axes, self._ref_choice(f.rot_axis, f)),
                 Choice("copy", "Keep", self.MOVE_COPY, "copy" if f.copy else "move")]

        def apply(f, v):
            f.offset = (v["x"], v["y"], v["z"])
            f.angle, f.copy = v["angle"], v["copy"] == "copy"
            f.rot_axis = self._take_ref(f, v["rot_axis"])

        self.win._begin_session(title, items, f, new, apply)
        self.win.gimbal_for(f, "move")  # arrows and rings on the model set these too

    def _mirror_session(self, f: Feature, title: str, new: bool):
        planes = self._plane_choices(f, new)
        items = [Choice("plane", "Plane", planes, self._ref_choice(f.plane, f)),
                 Number("offset", "At", f.value, lo=-1e5, hi=1e5),
                 Choice("copy", "Keep", self.MOVE_COPY, "copy" if f.copy else "move")]

        def apply(f, v):
            f.value, f.copy = v["offset"], v["copy"] == "copy"
            f.plane = self._take_ref(f, v["plane"])
            self.win.tool_bar.show_item("offset", f.plane not in ("ref", "face"))  # a plane step or face is where it is

        self.win._begin_session(title, items, f, new, apply)

    def mirror_step(self, step: int | None = None):
        """Mirror a step's change (a hole, a cut, a boss…) across a plane: a world plane (at first
        through the middle of the part) or a construction plane (the one selected, if any)."""
        step = self._step_to_repeat(step, "Mirror")
        if step is None:
            return
        p = patterns.new_pattern("mirror")
        f = Feature("pattern", section_refs=[step], pattern=p)
        sel = self.win.plane_step(self.win.view.sel_plane)  # a construction plane (it is before the new step)
        if sel is not None:
            p["plane"], f.datum_ref = "ref", sel
        else:
            p["offset"] = self._middle(p["plane"])
        self._mirror_step_session(f, "Mirror", new=True)

    def _middle(self, plane: str) -> float:
        """Where the world plane `plane` halves the part (along its normal)."""
        if self.win.doc.part is None:
            return 0.0
        c = self.win.doc.part.bounding_box().center()
        n = patterns.PLANE_NORMALS[plane]
        return float(round(c.X * n[0] + c.Y * n[1] + c.Z * n[2], 6))

    def _mirror_step_session(self, f: Feature, title: str, new: bool):
        p = f.pattern
        planes = self.MIRROR_PLANES + self.plane_steps(self.win._step_position(f, new))
        items = [Choice("plane", "Across", planes, self._ref_choice(p["plane"], f)),
                 Number("offset", "At", p["offset"], lo=-1e5, hi=1e5)]

        def apply(f, v):
            p = f.pattern
            plane = self._take_ref(f, v["plane"])
            field = self.win.tool_bar.fields["offset"]
            if plane != p["plane"] and plane != "ref":  # another world plane: through the part's middle again
                v["offset"] = self._middle(plane)
                field.blockSignals(True)
                field.set_value(v["offset"])
                field.blockSignals(False)
            p["plane"], p["offset"] = plane, v["offset"]
            self.win.tool_bar.show_item("offset", plane != "ref")

        self.win._begin_session(title, items, f, new, apply)

    def revolve(self):
        i = self._sketch_for_extrude()
        if i is None:
            self.win.picks.say("Revolve", "Draw a closed shape in a sketch first.", "Sketch", self.win.shortcut_sketch)
            return
        sketch = self.win.doc.features[i].sketch
        if len(sketch.profile_faces()) > 1 and not sketch.selected_regions():
            self.win.enter_sketch(i)
            self.win.statusBar().showMessage("Click the regions to revolve (Ctrl+click for several), then finish the sketch.",
                                         12000)
            return
        chosen = sorted(sketch.selected_regions())
        profiles = [list(next(p for p in sketch.selection if sketch.region_at(*p) == r)) for r in chosen] or None
        self._revolve_session(Feature("revolve", sketch_ref=i, value=360.0, axis="v", profiles=profiles),
                              "Revolve", new=True)

    def sweep(self):
        profile_ref = self._sketch_for_extrude()
        if profile_ref is None:
            self.win.picks.say("Sweep", "Draw the shape to sweep in a sketch first.", "Sketch", self.win.shortcut_sketch)
            return
        profile = self.win.doc.features[profile_ref].sketch
        picked = [list(p) for p in profile.selection] or None
        if len(profile.profile_faces(picked)) != 1:
            self.win.picks.say("Sweep", "The sketch to sweep needs exactly one closed shape (or one of its regions picked).")
            return
        paths = [(i, f"{i}: {f.name}") for i, f in enumerate(self.win.doc.features)
                 if f.kind == "sketch" and i != profile_ref and f.sketch.lines]
        if not paths:
            self.win.picks.say("Sweep", "Draw the path to follow in another sketch: joined lines.", "Sketch", self.win.shortcut_sketch)
            return
        f = Feature("sweep", sketch_ref=profile_ref, path_ref=paths[0][0], profiles=picked)
        self._sweep_session(f, "Sweep", new=True)

    def sweep_paths(self, f: Feature, before: int) -> list[tuple[int, str]]:
        """(step, name) of the sketches before `before` a sweep can follow (any with lines)."""
        return [(i, f"{i}: {g.name}") for i, g in enumerate(self.win.doc.features[:before])
                if g.kind == "sketch" and i != f.sketch_ref and g.sketch.lines]

    def _sweep_session(self, f: Feature, title: str, new: bool):
        """Which sketch the profile follows, and Add or Cut; previewed as it changes."""
        paths = self.sweep_paths(f, self.win._step_position(f, new))
        if f.path_ref not in [i for i, _ in paths]:
            paths.append((f.path_ref, f"{f.path_ref}: (gone)"))
        items = [Choice("path", "Along", [(str(i), name) for i, name in paths], str(f.path_ref), menu=len(paths) > 2),
                 Choice("op", "Operation", self.ADD_CUT, "cut" if f.cut else "add")]

        def apply(f, v):
            f.path_ref, f.cut = int(v["path"]), v["op"] == "cut"

        self._shape_session(title, items, f, new, apply)

    def loft_sections(self, before: int) -> list[tuple[int, str]]:
        """(step, name) of the sketches before `before` with one closed profile (loft sections)."""
        return [(i, f"{i}: {g.name}") for i, g in enumerate(self.win.doc.features[:before])
                if g.kind == "sketch" and len(g.sketch.profile_faces()) == 1]

    def loft(self):
        sections = self.loft_sections(self.win.doc.applied)
        if len(sections) < 2:
            self.win.picks.say("Loft", "Loft runs between two or more sketches, on different planes, with one closed shape each.",
                               "Sketch", self.win.shortcut_sketch)
            return
        first = sections[0][0]
        plane = self.win.doc.features[first].sketch.plane
        apart = next((i for i, _ in sections[1:] if self.win.doc.features[i].sketch.plane != plane), sections[1][0])
        self._loft_session(Feature("loft", section_refs=[first, apart]), "Loft", new=True)

    def _loft_session(self, f: Feature, title: str, new: bool):
        """The sections in order: From, Then… (— ends the list), To; Add or Cut; previewed as it changes."""
        sections = self.loft_sections(self.win._step_position(f, new))
        known = {i for i, _ in sections}
        sections += [(i, f"{i}: (gone)") for i in f.section_refs if i not in known]
        options = [(str(i), name) for i, name in sections]
        slots = min(len(sections), max(4, len(f.section_refs) + 1))
        refs = [str(i) for i in f.section_refs] + ["none"] * slots
        items = [Choice(f"s{k}", "From" if k == 0 else "Then",
                        options if k < 2 else [("none", "—")] + options, refs[k], menu=len(options) > 2)
                 for k in range(slots)]
        items.append(Choice("op", "Operation", self.ADD_CUT, "cut" if f.cut else "add"))

        def picked(v):
            out = []
            for k in range(slots):
                s = v[f"s{k}"]
                if s != "none" and (not out or out[-1] != int(s)):
                    out.append(int(s))
            return out

        def validate(v):
            return None if len(set(picked(v))) >= 2 else "Pick at least two different sections"

        def apply(f, v):
            f.section_refs, f.cut = picked(v), v["op"] == "cut"

        self._shape_session(title, items, f, new, apply, validate)

    def hole(self):
        """A screw hole in the selected planar face, where it was clicked (else its middle)."""
        if len(self.win.view.sel_faces) != 1:
            self.win.picks.ask("Hole", "Click the flat face where the hole goes", picks.FLAT_FACE, self.hole)
            return
        face = next(iter(self.win.view.sel_faces))
        info = self.win.doc.mesh.faces[face]
        if info.normal is None:
            self.win.picks.ask("Hole", "Holes go in flat faces: click one where the hole goes", picks.FLAT_FACE, self.hole)
            return
        click = getattr(self.win, "_face_click", None)
        at = click[1] if click and click[0] == face else tuple(map(float, info.center))
        size, kind = self.win._last_hole
        h = holes.new_hole(size, kind)
        h["from"] = holes.measure(self.win.doc.part, at, info.normal)
        f = Feature("hole", face=(at, tuple(map(float, info.normal))), hole=h)
        self.win._hole_session(f, "Hole", new=True)

    def _step_of_face(self, face: int) -> int | None:
        """The latest step that made this face of the model (None: none found)."""
        for i in range(self.win.doc.applied - 1, -1, -1):
            if self.win.doc.features[i].kind != "sketch" and face in self.win.doc.step_outline(i)[0]:
                return i
        return None

    def _faces_by_edges(self) -> list[int]:
        """The model faces either side of the selected edges (a hole's rim: its wall and the face round it)."""
        m = self.win.doc.mesh
        if m is None:
            return []
        edges = [m._edge_shapes[e] for e in sorted(self.win.view.sel_edges) if 0 <= e < len(m._edge_shapes)]
        return [k for k, f in enumerate(m._face_shapes)
                if any(any(fe.wrapped.IsSame(e.wrapped) for fe in f.edges()) for e in edges)]

    def _step_to_repeat(self, step: int | None, title: str) -> int | None:
        """The step a pattern or mirror repeats: given, or the one that made the selected face (or a face
        by the selected edge: a hole's rim), or the one picked in the History panel. None (with a hint)
        if there is none that can be."""
        if step is None:
            faces = sorted(self.win.view.sel_faces)
            if faces:
                step = self._step_of_face(faces[0])
            elif self.win.view.sel_edges:
                made = [s for s in (self._step_of_face(k) for k in self._faces_by_edges()) if s is not None]
                step = max(made) if made else None
            else:
                step = self.win._current_step()
        if (step is None or not 0 <= step < len(self.win.doc.features)
                or self.win.doc.features[step].kind in ("sketch", "plane", "axis")):
            self.win.picks.ask(title, "Click a face or rim of the hole, cut or boss to repeat (or pick its step in History)",
                               picks.FACE_OR_RIM, self.pattern if title == "Pattern" else self.mirror_step)
            return None
        if step >= self.win.doc.applied:
            self.win.picks.say(title, "That step is rolled back: roll forward past it first.", "Roll to end",
                               lambda: self.win.roll_to(None))
            return None
        return step

    def pattern(self, step: int | None = None):
        """Repeat a step's change (a hole, a cut, a boss…) in a row, a grid or around an axis. The step
        is the one that made the selected face, or the one picked in the History panel. A selected
        round edge is the axis to turn about."""
        step = self._step_to_repeat(step, "Pattern")
        if step is None:
            return
        point = direction = None
        m = self.win.doc.mesh
        # a round edge picked with the face is the axis to turn about (picked alone, it only named the step)
        for e in sorted(self.win.view.sel_edges) if self.win.view.sel_faces else []:
            circle = refs._circle(m._edge_shapes[e]) if m is not None and e < len(m._edge_shapes) else None
            if circle is not None:
                point, direction = tuple(map(float, circle[0])), tuple(map(float, circle[1]))
                break
        p = patterns.new_pattern("circular" if direction is not None else "linear", point, direction)
        self.win._pattern_session(Feature("pattern", section_refs=[step], pattern=p), "Pattern", new=True)

    def _picked_face_sigs(self) -> list | None:
        """Signatures of the selected model faces (to find them again on rebuild), or None."""
        m = self.win.doc.mesh
        faces = sorted(f for f in self.win.view.sel_faces if m is not None and 0 <= f < len(m._face_shapes))
        if not faces:
            return None
        topo = refs.topology(self.win.doc.part)
        return [refs.face_signature(topo, m._face_shapes[f]) for f in faces]

    def shell(self):
        """Hollow out the body the selected faces are on, leaving them open."""
        sigs = self._picked_face_sigs()
        if not sigs:
            self.win.picks.ask("Shell", "Click the faces to leave open", picks.FACES, self.shell)
            return
        self.win._shell_session(Feature("shell", value=self.win._last_shell, ref_sigs=sigs), "Shell", new=True)

    def thicken(self):
        """Grow the selected faces (flat or curved) by a thickness."""
        sigs = self._picked_face_sigs()
        if not sigs:
            self.win.picks.ask("Thicken", "Click the faces to thicken", picks.FACES, self.thicken)
            return
        self.win._shell_session(Feature("thicken", value=self.win._last_shell, ref_sigs=sigs), "Thicken", new=True)

    def offset_faces(self):
        """Move the selected faces (flat or curved) out or in, the faces around them following."""
        sigs = self._picked_face_sigs()
        if not sigs:
            self.win.picks.ask("Offset face", "Click the faces to move", picks.FACES, self.offset_faces)
            return
        self.win._value_session(Feature("offset_face", value=1.0, ref_sigs=sigs), "Offset face", "Distance (+ out)",
                            new=True, lo=-1e5, hi=1e5, nonzero=True)

    def tilt_face(self):
        """Turn the selected flat face about one of its straight edges (the selected edge, if one of
        the face's is selected too), the faces around it following."""
        m = self.win.doc.mesh
        faces = [k for k in self.win.view.sel_faces if m is not None and 0 <= k < len(m._face_shapes)]
        shape = m._face_shapes[faces[0]] if len(faces) == 1 else None
        if shape is None or shape.geom_type.name != "PLANE":
            self.win.picks.ask("Tilt face", "Click the flat face to tilt", picks.FLAT_FACE, self.tilt_face)
            return
        mid = None
        for e in self.win.view.sel_edges:
            if 0 <= e < len(m._edge_shapes) and any(m._edge_shapes[e].wrapped.IsSame(g.wrapped) for g in shape.edges()):
                mid = tuple(map(float, m.edges[e].mid))
        pivot = kernel.pivot_edge(shape, mid)
        if pivot is None:
            self.win.picks.say("Tilt face", "That face has no straight edge to turn about.")
            return
        sigs = self._picked_face_sigs()
        f = Feature("tilt_face", value=5.0, ref_sigs=sigs, edges=[tuple(map(float, tuple(pivot @ 0.5)))])
        self._tilt_session(f, "Tilt face", new=True)

    def _tilt_session(self, f: Feature, title: str, new: bool):
        """The angle (> 0 leans the face out) and which of its straight edges it turns about; a ring on
        that edge turns it too."""
        i = next((k for k, x in enumerate(self.win.doc.features) if x is f), None)
        part = self.win.doc.step_shapes(i)[0] if i is not None else self.win.doc.part
        part = part if part is not None else self.win.doc.part
        try:
            shape = refs.resolve_any_face(refs.topology(part), f.ref_sigs[0], "its face")
        except Exception:
            shape = None
        mids, axes = [], []
        if shape is not None:
            n = np.asarray(tuple(shape.normal_at(shape.center())), float)
            c = np.asarray(tuple(shape.center()), float)
            for e in shape.edges():
                if e.geom_type.name != "LINE":
                    continue
                m_ = np.asarray(tuple(e @ 0.5), float)
                a = np.asarray(tuple((e @ 1) - (e @ 0)), float)
                d = np.cross(a / np.linalg.norm(a), n)
                if (c - m_) @ d < 0:
                    d = -d
                mids.append(tuple(map(float, m_)))
                axes.append(np.cross(d, n))  # turning right-handed about it leans the face out
        near = np.asarray(f.edges[0], float) if f.edges else None
        cur = 0 if near is None or not mids else int(np.argmin([np.linalg.norm(np.asarray(q) - near) for q in mids]))
        options = [(str(k), f"Edge {k + 1} of {len(mids)}") for k in range(len(mids))]
        rings = {str(k): (mids[k], axes[k]) for k in range(len(mids))}
        if shape is not None:  # construction axes: on the face's plane it leans out (+) or in (−) about
            size = max(shape.bounding_box().diagonal, 1.0)  # them; off it, it turns right-handed about them
            for j, name in self.win.axis_steps(self.win._step_position(f, new)):
                at = (self.win.doc.features[j].datum or {}).get("at")
                if j in self.win.doc.errors or not at:
                    continue
                p, a = np.asarray(at["point"], float), np.asarray(at["dir"], float)
                a /= np.linalg.norm(a)
                if np.linalg.norm(np.cross(a, n)) < 1e-6:
                    continue  # square to the face: turning about it changes nothing
                foot = tuple(map(float, p + a * float((c - p) @ a)))
                if abs(a @ n) > 1e-6 or abs((p - c) @ n) > 1e-6 * size:
                    options.append((f"ref:{j}", f"{name} (off the face)"))
                    rings[f"ref:{j}"] = (foot, a)
                    continue
                d = np.cross(a, n)
                if (c - p) @ d < 0:
                    d = -d
                options.append((f"ref:{j}", name))
                rings[f"ref:{j}"] = (foot, np.cross(d, n))
        start = f"ref:{f.datum_ref}" if f.datum_ref >= 0 and f"ref:{f.datum_ref}" in rings else str(cur)
        items = [Number("angle", "Tilt (+ out)", f.value, "angle", lo=-88.0, hi=88.0)]
        if len(options) > 1:
            items.append(Choice("pivot", "About", options, start, menu=len(options) > 3))

        def apply(f, v):
            f.value = v["angle"]
            key = v.get("pivot", start)
            if key.startswith("ref:"):
                f.datum_ref = int(key[4:])
            elif mids:
                f.datum_ref = -1
                f.edges = [mids[int(key)]]
            if key in rings and self.win._gimbal is not None and self.win._gimbal["feature"] is f:
                self.win._gimbal["centre"], self.win._gimbal["axis"] = rings[key]

        self.win._begin_session(title, items, f, new, apply)
        if start in rings:
            self.win.gimbal_for(f, "tilt", axis=rings[start][1], centre=rings[start][0])

    def _one_flat_face_sigs(self, title: str, what: str, again):
        """Signatures of the one selected flat face, or None (after saying what to select)."""
        m = self.win.doc.mesh
        faces = [k for k in self.win.view.sel_faces if m is not None and 0 <= k < len(m._face_shapes)]
        if len(faces) != 1 or m._face_shapes[faces[0]].geom_type.name != "PLANE":
            self.win.picks.ask(title, f"Click a flat face: {what}", picks.FLAT_FACE, again)
            return None
        return self._picked_face_sigs()

    @staticmethod
    def default_curve_radius(face) -> float:
        """A radius that fits any flat face: as long as its diagonal (twice its widest half)."""
        return float(round(max(face.bounding_box().diagonal, 1.0), 1))

    def slide_face(self):
        """Slide the selected flat face across its plane, the boss it tops (or the pocket it floors)
        moving with it."""
        sigs = self._one_flat_face_sigs("Slide face", "the top of a boss or the floor of a pocket", self.slide_face)
        if sigs:
            step = self.win.unit.snap * self.win.unit.mm * 5
            self._slide_session(Feature("slide_face", ref_sigs=sigs, offset=(step, 0.0, 0.0)), "Slide face", new=True)

    def _face_of(self, f: Feature, new: bool):
        """Step f's (first) picked face on the model as it is before f, or None."""
        i = next((k for k, x in enumerate(self.win.doc.features) if x is f), None)
        part = self.win.doc.step_shapes(i)[0] if i is not None else self.win.doc.part
        part = part if part is not None else self.win.doc.part
        try:
            return refs.resolve_any_face(refs.topology(part), f.ref_sigs[0], "its face")
        except Exception:
            return None

    @staticmethod
    def _direction_name(d) -> str:
        """'X', '−Y'... for a world axis direction, else ''."""
        for k, name in enumerate("XYZ"):
            if abs(abs(d[k]) - 1) < 1e-6:
                return name if d[k] > 0 else "−" + name
        return ""

    def _slide_session(self, f: Feature, title: str, new: bool):
        """How far the face slides in two directions across it; arrows on the face drag it too."""
        shape = self._face_of(f, new)
        names, frame, centre = ("Along", "Across"), None, None
        if shape is not None:
            n = np.asarray(tuple(shape.normal_at(shape.center())), float)
            frame = kernel.face_frame(n)
            centre = np.asarray(tuple(shape.center()), float)
            names = tuple(f"Along {self._direction_name(d)}" if self._direction_name(d) else default
                          for d, default in zip(frame, names))
        items = [Number("u", names[0], f.offset[0], lo=-1e5, hi=1e5), Number("v", names[1], f.offset[1], lo=-1e5, hi=1e5)]

        def apply(f, v):
            f.offset = (v["u"], v["v"], 0.0)

        def validate(v):
            return "Slide it some way" if abs(v["u"]) < 1e-9 and abs(v["v"]) < 1e-9 else None

        self.win._begin_session(title, items, f, new, apply, validate=validate)
        if frame is not None:
            self.win.gimbal_for(f, "slide", frame=frame, centre=centre)

    def curve_face(self):
        """Replace the selected flat face with a dome or a barrel through its farthest points."""
        sigs = self._one_flat_face_sigs("Curve face", "the one to make curved", self.curve_face)
        if sigs:
            m = self.win.doc.mesh
            face = m._face_shapes[next(k for k in self.win.view.sel_faces if 0 <= k < len(m._face_shapes))]
            f = Feature("curve_face", ref_sigs=sigs, value=self.default_curve_radius(face), axis="ball")
            self._curve_session(f, "Curve face", new=True)

    def _curve_session(self, f: Feature, title: str, new: bool):
        """The radius, dome or barrel (and which way the barrel lies), out or in."""
        shape = self._face_of(f, new)
        lie = [("u", "Along"), ("v", "Across")]
        if shape is not None:
            u, v = kernel.face_frame(np.asarray(tuple(shape.normal_at(shape.center())), float))
            lie = [(k, f"Barrel along {self._direction_name(d)}" if self._direction_name(d) else f"Barrel {k.upper()}")
                   for k, d in (("u", u), ("v", v))]
        items = [Number("radius", "Radius", abs(f.value), lo=1e-3, hi=1e6),
                 Choice("shape", "Shape", [("ball", "Dome")] + lie, f.axis if f.axis in ("ball", "u", "v") else "ball"),
                 Choice("way", "Bulge", [("out", "Out"), ("in", "In")], "out" if f.value >= 0 else "in")]

        def apply(f, v):
            f.value = v["radius"] if v["way"] == "out" else -v["radius"]
            f.axis = v["shape"]

        self.win._begin_session(title, items, f, new, apply)

    def flush_face(self):
        """Line the selected flat face up with another selected flat face (or a construction plane):
        it moves, and turns if need be, onto that plane, the faces around it following."""
        m = self.win.doc.mesh
        faces = sorted(k for k in self.win.view.sel_faces if m is not None and 0 <= k < len(m._face_shapes))
        flat = [k for k in faces if m._face_shapes[k].geom_type.name == "PLANE"]
        planes = self.plane_steps(self.win.doc.applied)
        if len(flat) != len(faces) or not 1 <= len(flat) <= 2 or (len(flat) == 1 and not planes):
            self.win.picks.ask("Flush face", "Click the flat face to move, then the one to line it up with", picks.Want(
                ("face",), lambda win: None if set(picks.face_kinds(win)) != {"PLANE"} else picks.GO
                if len(picks.faces(win)) == 2 else picks.READY if len(picks.faces(win)) == 1 and planes else None,
                several=True), self.flush_face)
            return
        topo = refs.topology(self.win.doc.part)
        sigs = [refs.face_signature(topo, m._face_shapes[k]) for k in flat]
        f = Feature("flush_face", ref_sigs=sigs)
        if len(flat) == 1:
            f.datum_ref = int(planes[0][0][4:])
        self._flush_session(f, "Flush", new=True)

    def _flush_session(self, f: Feature, title: str, new: bool):
        """Which face moves, what it lines up with (the other face or a construction plane) and how
        far off it to stop (the gap)."""
        two = len(f.ref_sigs) == 2
        sigs = list(f.ref_sigs)
        planes = self.plane_steps(self.win._step_position(f, new))
        targets = ([("face", "The other face")] if two else []) + planes
        items = [Number("gap", "Gap", f.value, lo=-1e5, hi=1e5)]
        if two:
            items.insert(0, Choice("which", "Moves", [("0", "Face 1"), ("1", "Face 2")], "0"))
        if len(targets) > 1:
            items.append(Choice("to", "Onto", targets, f"ref:{f.datum_ref}" if f.datum_ref >= 0 else targets[0][0]))

        def apply(f, v):
            f.value = v["gap"]
            if two:
                f.ref_sigs = sigs if v["which"] == "0" else sigs[::-1]
            to = v.get("to", targets[0][0])
            f.datum_ref = int(to[4:]) if to.startswith("ref:") else -1

        self.win._begin_session(title, items, f, new, apply)

    def delete_faces(self):
        """Remove the selected faces; the faces around them extend to close the gap."""
        sigs = self._picked_face_sigs()
        if not sigs:
            self.win.picks.ask("Delete face", "Click the faces to remove: all of a fillet's or a hole's, say", picks.FACES,
                               self.delete_faces)
            return
        self.win._clear_model_selection()  # they are gone once it's done
        self.win._begin_session("Delete face", [], Feature("delete_face", ref_sigs=sigs), True, lambda f, v: None)

    THREAD_HANDS = [("right", "Right-hand"), ("left", "Left-hand")]
    ON_OFF = [("on", "On"), ("off", "Off")]

    def thread(self):
        """An ISO thread on the selected round face: outside on a rod, inside a hole."""
        m = self.win.doc.mesh
        faces = [f for f in self.win.view.sel_faces if m is not None and 0 <= f < len(m._face_shapes)]
        if not faces and len(self.win.view.sel_edges) == 1:  # a rod's or hole's rim: its round face
            faces = [k for k in self._faces_by_edges() if m._face_shapes[k].geom_type.name == "CYLINDER"]
        shape = m._face_shapes[faces[0]] if len(faces) == 1 else None
        if shape is None or shape.geom_type.name != "CYLINDER":
            self.win.picks.ask("Thread", "Click the outside of a rod or the wall of a hole (or its rim)", picks.ROUND, self.thread)
            return
        size = threads.default_size(shape)
        sig = refs.face_signature(refs.topology(self.win.doc.part), shape)
        f = Feature("thread", thread=threads.new_thread(size), value=0.0, ref_sigs=[sig])
        f.thread["span"] = threads.Round(shape).t1 - threads.Round(shape).t0
        self._thread_session(f, "Thread", new=True)

    def _thread_session(self, f: Feature, title: str, new: bool):
        t = f.thread
        span = float(t.get("span", 0.0))
        items = [Choice("size", "Size", [(k, threads.size_words(k)) for k in threads.SIZES], t["size"], menu=True),
                 Number("length", "Length", f.value if f.value > 0 else span, lo=1e-3, hi=1e5),
                 Choice("hand", "Hand", self.THREAD_HANDS, "left" if t.get("left") else "right"),
                 Choice("lead_in", "Lead-in", self.ON_OFF, "on" if t.get("lead_in", True) else "off")]

        def apply(f, v):
            whole = float(f.thread.get("span", span))
            f.value = 0.0 if v["length"] >= whole - 1e-6 else v["length"]  # all of it follows the face
            f.thread = {**f.thread, "size": v["size"], "left": v["hand"] == "left", "lead_in": v["lead_in"] == "on"}

        self.win._begin_session(title, items, f, new, apply)

    # -- ribs and lettering
    def rib(self):
        """A rib from the selected (or last) sketch's lines: each fills the gap it closes off against the
        part, in the sketch's plane (see ribs)."""
        feats = self.win.doc.features
        row = self.win._current_step()
        i = row if row is not None and feats[row].kind == "sketch" else next(
            (k for k in range(len(feats) - 1, -1, -1) if feats[k].kind == "sketch"), None)
        if i is None or not feats[i].sketch.lines or self.win.doc.part is None:
            self.win.picks.say("Rib", "Draw the rib as a line in a sketch across the part: wall to wall, or across an inside "
                               "corner.", "Sketch", self.win.shortcut_sketch)
            return
        self._rib_session(Feature("rib", sketch_ref=i, value=self.win._last_rib), "Rib", new=True)

    def _rib_session(self, f: Feature, title: str, new: bool):
        items = [Number("value", "Thickness", f.value, lo=1e-3, hi=1e4)]

        def apply(f, v):
            f.value = v["value"]
            self.win._last_rib = v["value"]

        self.win._begin_session(title, items, f, new, apply)

    LETTER_WAYS = [("raised", "Raised"), ("cut", "Cut in")]
    FONT_WORDS = [("sans", "Sans"), ("serif", "Serif"), ("mono", "Mono")]
    STYLE_WORDS = [("regular", "Regular"), ("bold", "Bold"), ("italic", "Italic")]

    def lettering(self):
        """Text raised on (or cut into) the selected face: flat, or round the outside of a rod."""
        m = self.win.doc.mesh
        faces = [k for k in self.win.view.sel_faces if m is not None and 0 <= k < len(m._face_shapes)]
        shape = m._face_shapes[faces[0]] if len(faces) == 1 else None
        kind = shape.geom_type.name if shape is not None else ""
        if kind not in ("PLANE", "CYLINDER") or kind == "CYLINDER" and not threads.Round(shape).external:
            self.win.picks.ask("Lettering", "Click a flat face, or the outside of a rod, for the letters", picks.FLAT_OR_ROUND,
                               self.lettering)
            return
        sig = refs.face_signature(refs.topology(self.win.doc.part), shape)
        t = {**ribs.new_lettering(), **self.win._last_lettering}
        f = Feature("lettering", ref_sigs=[sig], lettering=t)
        self._lettering_session(f, "Lettering", new=True, round_face=kind == "CYLINDER")

    def _lettering_session(self, f: Feature, title: str, new: bool, round_face: bool | None = None):
        t = f.lettering
        if round_face is None:  # (an edit: what the face is now)
            round_face = False
            try:
                topo = refs.topology(self.win.doc.step_shapes(self.win.doc.features.index(f))[0])
                round_face = refs.resolve_any_face(topo, f.ref_sigs[0], "its face").geom_type.name == "CYLINDER"
            except (ValueError, IndexError, AttributeError):
                pass
        items = [Words("text", "Text", t["text"], 160),
                 Number("size", "Size", t["size"], lo=0.1, hi=1e4),
                 Number("depth", "Depth", t["depth"], lo=0.01, hi=1e4),
                 Choice("way", "Letters", self.LETTER_WAYS, "cut" if t.get("cut") else "raised"),
                 Choice("font", "Font", self.FONT_WORDS, t["font"] if t["font"] in FONTS else "sans"),
                 Choice("style", "Style", self.STYLE_WORDS, t.get("style", "regular"))]
        if round_face:
            items += [Number("turn", "Turn", t.get("turn", 0.0), "angle", lo=-360.0, hi=360.0),
                      Number("dy", "Up", t.get("dy", 0.0), lo=-1e5, hi=1e5)]
        else:
            items += [Number("dx", "Across", t.get("dx", 0.0), lo=-1e5, hi=1e5),
                      Number("dy", "Up", t.get("dy", 0.0), lo=-1e5, hi=1e5)]

        def apply(f, v):
            new_t = {**f.lettering, "text": v["text"], "size": v["size"], "depth": v["depth"],
                     "cut": v["way"] == "cut", "font": v["font"], "style": v["style"], "dy": v["dy"]}
            new_t.update({"turn": v["turn"]} if "turn" in v else {"dx": v["dx"]})
            f.lettering = new_t
            self.win._last_lettering = {k: new_t[k] for k in ("text", "size", "depth", "cut", "font", "style")}

        self.win._begin_session(title, items, f, new, apply)

    def pushpull(self):
        """Push or pull the selected face: a flat one moves along its normal (the sides follow); a
        curved one moves out or in along its normal everywhere (an Offset face step)."""
        if len(self.win.view.sel_faces) != 1:
            self.win.picks.ask("Push/Pull", "Click the face to push or pull", picks.ONE_FACE, self.pushpull)
            return
        info = self.win.doc.mesh.faces[next(iter(self.win.view.sel_faces))]
        if info.normal is None:
            sigs = self._picked_face_sigs()
            self.win._value_session(Feature("offset_face", value=1.0, ref_sigs=sigs), "Push/pull (curved face)",
                                "Distance (+ out)", new=True, lo=-1e5, hi=1e5, nonzero=True)
            return
        f = Feature("pushpull", value=5.0, face=(tuple(map(float, info.center)), tuple(map(float, info.normal))))
        self.win._value_session(f, "Push/pull", "Distance (+ out)", new=True, lo=-1e5, hi=1e5, nonzero=True)

    def on_extrude_commit(self, dist: float, center: tuple, normal: tuple):
        """Drag-to-extrude: commit a pushpull feature from the drag distance."""
        self.win._value_feature = None
        if abs(dist) < 0.01:
            self.win.view.dismiss_value_box()
            return
        feature = Feature("pushpull", value=dist, face=(center, normal))
        if self.win.commit(feature):
            self.win._value_feature = feature
        else:
            self.win.view.dismiss_value_box()

    def on_offset_commit(self, dist: float, face: int):
        """Push/pull on a curved face: it moves out (or in) by the drag distance along its normal
        everywhere (an Offset face step), the faces around it following."""
        self.win._value_feature = None
        m = self.win.doc.mesh
        if abs(dist) < 0.01 or m is None or not 0 <= face < len(m._face_shapes):
            self.win.view.dismiss_value_box()
            return
        sig = refs.face_signature(refs.topology(self.win.doc.part), m._face_shapes[face])
        feature = Feature("offset_face", value=dist, ref_sigs=[sig])
        if self.win.commit(feature):
            self.win._value_feature = feature
        else:
            self.win.view.dismiss_value_box()

    def on_value_edit(self, kind: str, value: float):
        """A size typed into the value box left on the model after a drag."""
        f = self.win._value_feature
        expected = {"extrude": ("pushpull", "extrude", "offset_face"), "fillet": ("fillet",), "chamfer": ("chamfer",)}.get(kind, ())
        if f is None or f.kind not in expected or not any(x is f for x in self.win.doc.features):
            self.win._value_feature = None  # gone (undo, delete, reload): nothing to edit
            self.win.view.dismiss_value_box()
            return
        scrub, self.win._scrub_prev = self.win._scrub_prev, None
        if scrub is not None and scrub[0] is not f:
            scrub = None
        prev = scrub[1] if scrub is not None else f.value
        if (kind in ("fillet", "chamfer") and value <= 1e-4) or abs(value) < 0.01:
            self.win.statusBar().showMessage("Value too small", 5000)
            if scrub is not None:  # put back the size from before the scrub
                f.value = prev
                f.version += 1
                self.win._undo.pop()
                self.win.rebuild()
            self.win.view.set_post_value(f.value)
            return
        if scrub is None:  # a scrub already saved the undo snapshot
            self.win._push_undo()
        f.value = float(value)
        f.version += 1
        self.win.rebuild()
        idx = next(i for i, x in enumerate(self.win.doc.features) if x is f)
        if idx in self.win.doc.errors:
            msg = self.win.doc.errors[idx]
            f.value = prev
            f.version += 1
            self.win._undo.pop()
            self.win.rebuild()
            self.win.view.set_post_value(prev)
            self.win.picks.tell("Put back as it was", msg)
        if f.kind == "fillet":
            f.result_edges = self._fillet_result_edges(f)

    def on_value_scrub(self, kind: str, value: float):
        """Live size while the value box left after a drag is scrubbed; on_value_edit finishes it."""
        f = self.win._value_feature
        expected = {"extrude": ("pushpull", "extrude", "offset_face"), "fillet": ("fillet",), "chamfer": ("chamfer",)}.get(kind, ())
        if f is None or f.kind not in expected or not any(x is f for x in self.win.doc.features):
            return
        if (kind in ("fillet", "chamfer") and value <= 1e-4) or abs(value) < 0.01:
            return
        if self.win._scrub_prev is None or self.win._scrub_prev[0] is not f:
            self.win._scrub_prev = (f, f.value)
            self.win._push_undo()
        f.value = float(value)
        f.version += 1
        self.win.rebuild()

    def on_fillet_cancel(self):
        """Esc during a fillet drag: put the history back as it was before the drag."""
        idx = self.win._fillet_live_idx
        if idx is None:
            return
        f = self.win.doc.features[idx]
        was_mod = self.win._fillet_is_mod
        if was_mod:
            f.value = float(self.win._fillet_mod_prev)
            f.kind = self.win._fillet_mod_prev_kind or "fillet"
            f.version += 1
        else:
            self.win.doc.delete(idx)
        if self.win._undo:
            self.win._undo.pop()  # the snapshot pushed when the live preview started
        self.win._fillet_live_idx = None
        self.win._fillet_preview_r = None
        self.win._fillet_is_mod = False
        self.win._fillet_mod_prev = None
        self.win._fillet_mod_prev_kind = None
        self.win._fillet_preview_kind = None
        self.win.rebuild()
        if was_mod:
            f.result_edges = self._fillet_result_edges(f)

    def _fillet_edge_dirs(self, mids: list) -> list:
        """Aligned unit directions of picked edges; curved edges have no direction."""
        mesh = self.win.doc.mesh
        if mesh is None:
            return []
        dirs = []
        for m in mids:
            m_arr = np.asarray(m, float)
            best_e, best_d = None, 1e-4  # edge mid within ~0.1mm is the picked edge
            for e in mesh.edges:
                d = float(np.linalg.norm(e.mid - m_arr))
                if d < best_d:
                    best_e, best_d = e, d
            if best_e is None:
                dirs.append(None)
                continue
            if len(best_e.polyline) > 2:
                dirs.append(None)
                continue
            p = np.asarray(best_e.polyline, float)
            v = p[-1] - p[0]
            n = float(np.linalg.norm(v))
            dirs.append(tuple((v / n).tolist()) if n > 1e-9 else None)
        return dirs

    def _fillet_edge_refs(self, mids: list) -> list:
        """Sampled path for each picked mesh edge, preserving selection order."""
        mesh = self.win.doc.mesh
        if mesh is None:
            return []
        refs = []
        for mid in mids:
            point = np.asarray(mid, float)
            best = min(mesh.edges, key=lambda edge: float(np.linalg.norm(edge.mid - point)), default=None)
            if best is None or float(np.linalg.norm(best.mid - point)) >= 1e-4:
                refs.append(None)
            else:
                refs.append([tuple(map(float, p)) for p in best.polyline])
        return refs

    @staticmethod
    def _point_path_distance(point: np.ndarray, path: list) -> float:
        points = np.asarray(path, float)
        if len(points) == 1:
            return float(np.linalg.norm(point - points[0]))
        starts, directions = points[:-1], points[1:] - points[:-1]
        lengths_sq = np.einsum("ij,ij->i", directions, directions)
        fractions = np.divide(np.einsum("ij,ij->i", point - starts, directions), lengths_sq,
                              out=np.zeros_like(lengths_sq), where=lengths_sq > 1e-18)
        closest = starts + np.clip(fractions, 0, 1)[:, None] * directions
        return float(np.min(np.linalg.norm(closest - point, axis=1)))

    def _fillet_result_edges(self, f: Feature) -> list:
        """Mids of the curve edges this fillet created in the current mesh.

        A fillet rounds the picked edge into arc geometry: the midpoints of
        those arcs sit a constant distance from the picked edge's original
        line (r(√2-1) for a 90° edge, growing toward r on acute angles).
        Matching each curve mid against every picked edge's line therefore
        separates one fillet's arcs from another's, so a drag on a rounded
        arc maps back to its own fillet feature.
        """
        if f.kind != "fillet" or self.win.doc.mesh is None:
            return []
        mids = [tuple(map(float, e.mid)) for e in self.win.doc.mesh.edges
                if len(e.polyline) > 2]
        if f.edge_refs:
            fillets = [(i, feature) for i, feature in enumerate(self.win.doc.features)
                       if feature.kind == "fillet" and feature.edge_refs]
            target_index = next((i for i, feature in fillets if feature is f), None)
            result = []
            for mid in mids:
                point = np.asarray(mid, float)
                owner, best_score = None, float("inf")
                for index, feature in fillets:
                    paths = [path for path in feature.edge_refs if path]
                    if not paths or feature.value <= 0:
                        continue
                    distance = min(self._point_path_distance(point, path) for path in paths)
                    score = distance / feature.value
                    if distance <= feature.value + 1e-3 and score < best_score:
                        owner, best_score = index, score
                if owner == target_index:
                    result.append(mid)
            return result
        if not f.edge_dirs:  # legacy feature (saved before edge_dirs existed)
            return mids
        res = []
        for m in mids:
            m_arr = np.asarray(m, float)
            best = 1e30
            for mid_e, dir_e in zip(f.edges, f.edge_dirs):
                mid_arr = np.asarray(mid_e, float)
                dir_arr = np.asarray(dir_e, float)
                t = float(np.dot(m_arr - mid_arr, dir_arr))
                d = float(np.linalg.norm((m_arr - mid_arr) - t * dir_arr))
                if d < best:
                    best = d
            if best <= f.value + 1e-3:
                res.append(m)
        return res

    def _refresh_fillet_result_edges(self):
        """Refresh every fillet's ``result_edges`` from the current mesh.

        Fillets are found by matching a grabbed edge mid against ``result_edges``.
        Only the edited feature used to be refreshed, so after a second fillet
        (or any rebuild) earlier fillets kept mids that no longer exist — and
        a saved model kept them forever.  Re-derive for all fillets on every
        rebuild and after load.
        """
        for f in self.win.doc.features:
            if f.kind == "fillet":
                f.result_edges = self._fillet_result_edges(f)

    def _find_fillet_by_edge(self, mid: tuple) -> int | None:
        """Index of the fillet feature whose rounded edges contain `mid`, else None."""
        m = np.asarray(mid, float)
        best, best_d = None, 1e-4  # require an exact-ish match (within ~0.1mm)
        for i, f in enumerate(self.win.doc.features):
            if f.kind != "fillet" or not f.result_edges:
                continue
            for re in f.result_edges:
                d = float(np.linalg.norm(np.asarray(re, float) - m))
                if d < best_d:
                    best, best_d = i, d
        return best

    def on_fillet_commit(self, radius: float, mids: list, kind: str = "fillet"):
        """Finalize an edge drag: commit a new fillet/chamfer, or edit an existing fillet.

        ``kind`` is "fillet" when the drag pushed toward the body and "chamfer" when it pulled
        away; dragging an existing fillet the other way turns it into a chamfer.

        - New fillet: the live temp feature is finalized in place; if the fillet
          is still failing at release the temp feature is rolled back so the model
          returns to the pre-drag state.
        - Edit (existing fillet): the feature's radius is changed in place; if the
          new radius makes the fillet fail the radius is reverted to its pre-drag
          value; dragging to ~0 removes the fillet.
        """
        mids = [tuple(map(float, m)) for m in mids]
        self.win._value_feature = None
        f = self._fillet_commit_feature(radius, mids, kind)
        # The value box stays on the model only if the feature exists at the dragged size.
        if (f is not None and any(x is f for x in self.win.doc.features) and abs(f.value - radius) < 1e-9
                and f.kind == kind):
            self.win._value_feature = f
        else:
            self.win.view.dismiss_value_box()

    def _fillet_commit_feature(self, radius: float, mids: list, kind: str = "fillet"):
        """on_fillet_commit's work; returns the fillet/chamfer feature it made or edited, if any."""
        if self.win._fillet_live_idx is not None:
            idx = self.win._fillet_live_idx
            f = self.win.doc.features[idx]
            if self.win._fillet_is_mod:
                if radius > 1e-4:
                    f.kind = kind
                    f.value = float(radius)
                    f.version += 1
                    self.win.rebuild()
                    if idx in self.win.doc.errors:
                        # New size invalid: back to the pre-drag fillet.
                        failed = self.win.doc.errors[idx]
                        f.value = float(self.win._fillet_mod_prev or f.value)
                        f.kind = self.win._fillet_mod_prev_kind or "fillet"
                        f.version += 1
                        self.win.rebuild()
                        f.result_edges = self._fillet_result_edges(f)
                        self.win.picks.tell("Put back as it was", failed)
                    else:
                        f.result_edges = self._fillet_result_edges(f)
                else:
                    # Dragged to ~0: remove the fillet.
                    self.win.doc.delete(idx)
                    self.win.rebuild()
            else:
                if radius > 1e-4:
                    f.kind = kind
                    f.value = float(radius)
                    f.version += 1
                    self.win.rebuild()
                    if idx in self.win.doc.errors:
                        self.win.doc.delete(idx)
                        self.win.rebuild()
                    else:
                        f.result_edges = self._fillet_result_edges(f)
                else:
                    self.win.doc.delete(idx)
                    self.win.rebuild()
            self.win._fillet_live_idx = None
            self.win._fillet_preview_r = None
            self.win._fillet_is_mod = False
            self.win._fillet_mod_prev = None
            self.win._fillet_mod_prev_kind = None
            self.win._fillet_preview_kind = None
            return f
        if radius > 1e-4:
            feature = Feature(kind, value=float(radius), edges=mids,
                              edge_dirs=self._fillet_edge_dirs(mids), edge_refs=self._fillet_edge_refs(mids))
            if self.win.commit(feature):
                feature.result_edges = self._fillet_result_edges(feature)
                return feature
        return None

    def on_fillet_preview(self, radius: float, mids: list, kind: str = "fillet"):
        """Live fillet/chamfer: keep the feature in the history while dragging.

        ``kind`` follows the drag direction (push: fillet, pull: chamfer) and may change
        mid-drag; the live feature switches with it.

        The first move decides whether the drag edits an existing fillet (the
        selected edge's mid matches a fillet feature's result_edges) or creates
        a new one.  Either way the radius is changed in place and the model is
        rebuilt (throttled to >= 0.05mm).  Editing also refreshes the fillet's
        result_edges so the next drag can find it again.
        """
        mids = [tuple(map(float, m)) for m in mids]
        if self.win._fillet_live_idx is None:
            self.win._push_undo()  # remember the pre-drag history
            mod_idx = self._find_fillet_by_edge(mids[0])
            if mod_idx is not None:
                self.win._fillet_live_idx = mod_idx
                self.win._fillet_is_mod = True
                self.win._fillet_mod_prev = self.win.doc.features[mod_idx].value
                self.win._fillet_mod_prev_kind = self.win.doc.features[mod_idx].kind
            else:
                self.win._fillet_live_idx = self.win.doc.add(Feature(kind, value=float(radius), edges=mids,
                                                             edge_dirs=self._fillet_edge_dirs(mids),
                                                             edge_refs=self._fillet_edge_refs(mids)))
            self.win._fillet_preview_r = None
        elif (self.win._fillet_preview_r is not None and abs(radius - self.win._fillet_preview_r) < 0.05
              and kind == self.win._fillet_preview_kind):
            return  # not worth a rebuild this frame
        f = self.win.doc.features[self.win._fillet_live_idx]
        f.kind = kind
        f.value = float(radius)
        f.version += 1
        sel_edges = set(self.win.view.sel_edges)
        sel_faces = set(self.win.view.sel_faces)
        self.win.rebuild()  # runs the kernel + refresh (clears selection); re-apply it
        self.win.view.sel_edges = sel_edges
        self.win.view.sel_faces = sel_faces
        if self.win._fillet_is_mod:
            f.result_edges = self._fillet_result_edges(f)
        self.win._fillet_preview_r = radius
        self.win._fillet_preview_kind = kind

    def _edge_feature(self, kind):
        if not self.win.view.sel_edges:
            self.win.picks.ask(kind.title(), f"Click the edges to {'round' if kind == 'fillet' else 'bevel'}", picks.EDGES,
                               self.fillet if kind == "fillet" else self.chamfer)
            return
        mids = [tuple(map(float, self.win.doc.mesh.edges[i].mid)) for i in sorted(self.win.view.sel_edges)]
        dirs = self._fillet_edge_dirs(mids) if kind == "fillet" else []
        refs = self._fillet_edge_refs(mids) if kind == "fillet" else []
        f = Feature(kind, value=1.0, edges=mids, edge_dirs=dirs, edge_refs=refs)
        self.win._value_session(f, kind.title(), "Radius" if kind == "fillet" else "Size", new=True, lo=1e-4, hi=1e4)

    def fillet(self):
        self._edge_feature("fillet")

    def chamfer(self):
        self._edge_feature("chamfer")
