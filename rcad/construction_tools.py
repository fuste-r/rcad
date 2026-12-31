"""Construction planes and axes in the app: made from what is selected, shown in the view, sketched on,
and offered as the axis of patterns and revolves."""
from __future__ import annotations

import numpy as np

from . import construction, datum, refs, picks
from .kernel import Feature
from .sketch import Sketch, SketchPlane
from .tool_bar import Choice, Number

FLIP = [("no", "As is"), ("yes", "Flipped")]


class ConstructionMixin:
    """Mixed into MainWindow."""

    # -- in the view
    def _sync_construction(self):
        """Put the applied, switched-on plane and axis steps in the view."""
        v, planes, axes = self.view, {}, []
        for i, f in enumerate(self.doc.features[:self.doc.applied]):
            if f.kind not in ("plane", "axis") or not f.visible or f.hidden or i in self.doc.errors:
                continue
            at = (f.datum or {}).get("at")
            if at is None:
                continue
            label = f.name or f.kind.title()
            if f.kind == "plane":
                planes[f"#{i}"] = dict(at, label=label)
            else:
                axes.append(dict(at, label=label))
        v.construction_planes, v.construction_axes = planes, axes
        for attr in ("sel_plane", "hover_plane"):
            if getattr(v, attr) is not None and getattr(v, attr) not in datum.PLANES and getattr(v, attr) not in planes:
                setattr(v, attr, None)

    @staticmethod
    def plane_step(key) -> int | None:
        """The step of a construction plane's view key ("#<step>"), else None."""
        return int(key[1:]) if isinstance(key, str) and key.startswith("#") else None

    # -- picking what a plane or axis is made from
    def _picked(self):
        """(flat faces, round faces, straight edges, round edges) selected, as B-rep shapes."""
        m = self.doc.mesh
        flat, curved, lines, rounds = [], [], [], []
        if m is None:
            return flat, curved, lines, rounds
        for k in sorted(self.view.sel_faces):
            if 0 <= k < len(m._face_shapes):
                face = m._face_shapes[k]
                (flat if face.geom_type.name == "PLANE" else curved).append(face)
        for k in sorted(self.view.sel_edges):
            if 0 <= k < len(m._edge_shapes):
                e = m._edge_shapes[k]
                if refs._line_dir(e) is not None:
                    lines.append(e)
                elif refs._circle(e) is not None:
                    rounds.append(e)
        return flat, curved, lines, rounds

    def _picked_points(self) -> list:
        """The selected model corners, as B-rep vertices."""
        m = self.doc.mesh
        if m is None:
            return []
        return [m._vertex_shapes[k] for k in sorted(self.view.sel_verts) if 0 <= k < len(m._vertex_shapes)]

    def _count_name(self, kind: str) -> str:
        return f"{kind.title()} {sum(1 for f in self.doc.features if f.kind == kind) + 1}"

    def construct_plane(self):
        """A construction plane from the selection: offset from a plane or a flat face, midway between two
        flat faces, or turned about a straight edge (from the face selected with it, else the world
        plane the edge lies in). With nothing selected: 10 mm above XY."""
        key = self.view.sel_plane
        flat, curved, lines, rounds = self._picked()
        points = self._picked_points()
        topo = refs.Topology(self.doc.part) if self.doc.part is not None else None
        sigs, ref = [], -1
        if points:
            if len(points) != 3 or flat or curved or lines or rounds:
                self.picks.ask("Plane", "A plane goes through three corners: click them", picks.Want(
                    ("corner",), lambda win: picks.GO if len(win.view.sel_verts) == 3 else None, several=True), self.construct_plane)
                return
            d, sigs = construction.new_plane("points"), [refs.vertex_signature(topo, p) for p in points]
        elif self.plane_step(key) is not None:
            d, ref = construction.new_plane("offset", "step"), self.plane_step(key)
        elif key is not None:
            d = construction.new_plane("offset", datum.PLANES[key][0])
        elif len(flat) == 2 and not lines:
            d = construction.new_plane("mid")
            sigs = [refs.face_signature(topo, f) for f in flat]
        elif len(lines) == 1 and len(flat) <= 1:
            line = refs._line_dir(lines[0])
            if flat:
                d = construction.new_plane("angle", "face")
                sigs = [refs.face_signature(topo, flat[0])]
            else:
                base = next((name for name, (n, _) in construction.WORLD.items()
                             if abs(float(np.dot(n, line))) < 1e-6), None)
                if base is None:
                    self.picks.ask("Plane", "Click the face to turn the plane from (this edge runs along no world plane)",
                                   picks.Want(("face", "edge"), lambda win: picks.GO if picks.face_kinds(win) == ["PLANE"]
                                              else None, several=True), self.construct_plane)
                    return
                d = construction.new_plane("angle", base)
            sigs.append(refs.edge_signature(topo, lines[0]))
        elif len(flat) == 1 and not lines:
            d = construction.new_plane("offset", "face")
            sigs = [refs.face_signature(topo, flat[0])]
        elif not (flat or curved or lines or rounds):
            d = construction.new_plane("offset", "XY")
        else:
            self.picks.ask("Plane", "Click a flat face or plane (to offset), two flat faces (midway), a straight edge (to turn "
                           "about) or three corners", picks.ANYTHING, self.construct_plane)
            return
        f = Feature("plane", self._count_name("plane"), datum=d, ref_sigs=sigs, datum_ref=ref)
        self._plane_session(f, "Plane", new=True)

    def construct_axis(self):
        """A construction axis from the selection: of a round edge or face, along a straight edge,
        where two flat faces meet, or through the centres of two round edges."""
        flat, curved, lines, rounds = self._picked()
        points = self._picked_points()
        topo = refs.Topology(self.doc.part) if self.doc.part is not None else None
        if points and len(points) == 2 and not (flat or curved or lines or rounds):
            d, sigs = construction.new_axis("points"), [refs.vertex_signature(topo, p) for p in points]
        elif points:
            self.picks.ask("Axis", "An axis goes through two corners: click them", picks.Want(
                ("corner",), lambda win: picks.GO if len(win.view.sel_verts) == 2 else None, several=True), self.construct_axis)
            return
        elif len(rounds) == 2 and not (flat or curved or lines):
            d, sigs = construction.new_axis("centres"), [refs.edge_signature(topo, e) for e in rounds]
        elif len(rounds) == 1 and not (flat or curved or lines):
            d, sigs = construction.new_axis("round"), [refs.edge_signature(topo, rounds[0])]
        elif len(curved) == 1 and not (flat or lines or rounds):
            d, sigs = construction.new_axis("round"), [refs.face_signature(topo, curved[0])]
        elif len(lines) == 1 and not (flat or curved or rounds):
            d, sigs = construction.new_axis("edge"), [refs.edge_signature(topo, lines[0])]
        elif len(flat) == 2 and not (curved or lines or rounds):
            d, sigs = construction.new_axis("faces"), [refs.face_signature(topo, f) for f in flat]
        else:
            self.picks.ask("Axis", "Click a round face or edge, a straight edge, two flat faces that meet, or two corners",
                           picks.ANYTHING, self.construct_axis)
            return
        self._axis_session(Feature("axis", self._count_name("axis"), datum=d, ref_sigs=sigs), "Axis", new=True)

    # -- settings
    def _plane_session(self, f: Feature, title: str, new: bool):
        d = f.datum
        items = []
        if d["type"] == "offset":
            items.append(Number("dist", "Offset", d["dist"], lo=-1e5, hi=1e5))
        if d["type"] == "angle":
            items.append(Number("angle", "Angle", d["angle"], quantity="angle", lo=-360, hi=360))
        if d["type"] in ("offset", "angle") and d["base"] in construction.WORLD:
            items.append(Choice("base", "From", [(k, k) for k in construction.WORLD], d["base"]))
        items.append(Choice("flip", "Facing", FLIP, "yes" if d["flip"] else "no"))

        def apply(f, v):
            d = f.datum
            for k in ("dist", "angle", "base"):
                if k in v:
                    d[k] = v[k]
            d["flip"] = v["flip"] == "yes"

        self._begin_session(title, items, f, new, apply)

    def _axis_session(self, f: Feature, title: str, new: bool):
        def apply(f, v):
            f.datum["flip"] = v["flip"] == "yes"

        self._begin_session(title, [Choice("flip", "Direction", FLIP, "yes" if f.datum["flip"] else "no")],
                            f, new, apply)

    # -- using them
    def sketch_on_step(self, i: int | None = None):
        """Start a sketch on construction plane step i (the one selected in the view or the panel)."""
        if i is None:
            i = self.plane_step(self.view.sel_plane)
        if i is None:
            i = self._current_step()
        f = self.doc.features[i] if i is not None and 0 <= i < len(self.doc.features) else None
        if f is None or f.kind != "plane":
            if self.plane_steps(self.doc.applied):
                self.picks.ask("Sketch", "Click the construction plane to draw on", picks.CONSTRUCTION_PLANE, self.sketch_on_step)
            else:
                self.picks.say("Sketch on plane", "There is no construction plane yet.", "Plane", self.construct_plane)
            return
        at = (f.datum or {}).get("at")
        if i >= self.doc.applied or i in self.doc.errors or at is None:
            self.picks.say("Sketch on plane", "That plane isn't built: it is rolled back or failed.")
            return
        plane = SketchPlane(*(tuple(map(float, at[k])) for k in ("origin", "xdir", "normal")))
        self.view.sel_plane = None
        self._push_undo()
        n = sum(1 for g in self.doc.features if g.kind == "sketch") + 1
        self.enter_sketch(self.doc.add(Feature("sketch", f"Sketch {n}", sketch=Sketch(plane), datum_ref=i)))

    def axis_steps(self, before: int) -> list[tuple[int, str]]:
        """(step, name) of the axis steps before position `before` (a pattern or revolve may use them)."""
        return [(i, g.name or f"Axis #{i}") for i, g in enumerate(self.doc.features[:before]) if g.kind == "axis"]

    def _step_position(self, f: Feature, new: bool) -> int:
        """Where f is (or, new, where it will go: at the rollback marker)."""
        if new:
            return self.doc.applied
        return next(i for i, g in enumerate(self.doc.features) if g is f)
