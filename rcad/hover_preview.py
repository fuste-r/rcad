"""Hover previews: with the pointer over a tool's button (beside the selection, or in the tool
line's lists), the model shows dashed what that tool would do to the current selection, at the
size it would start with, before the tool starts.

The step is built on a copy of the current shape (nothing in the history changes) and only the
edges it adds are drawn: a fillet's rounded edges, the moved face's outline, the new body's
edges. Tools that don't change the shape (sketching, picking, moving bodies) show nothing."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QTimer

from .kernel import Feature, pivot_edge

DELAY_MS = 150  # the pointer has to rest on a button this long before the preview is built
SAMPLES = 24  # points along each curved edge drawn


def tool_name(label: str) -> str:
    """"◐ Fillet" -> "fillet", "↕️ Push/Pull" -> "push/pull": the label without its icon."""
    return label.split(" ", 1)[-1].strip().lower()


class HoverPreviewMixin:
    """Mixed into MainWindow: hover_tool(label) when the pointer rests on a tool button, "" when it leaves."""

    def _init_hover_preview(self):
        self._hover_label = ""
        self._hover_cache = {}
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(DELAY_MS)
        self._hover_timer.timeout.connect(self.show_hover_preview)

    def hover_tool(self, label: str):
        """The pointer came onto the button for `label` ("" : it left the buttons)."""
        self._hover_label = label
        if not label:
            self._hover_timer.stop()
            self.clear_hover_preview()
            return
        self._hover_timer.start()

    def clear_hover_preview(self):
        if self.view.hover_preview:
            self.view.hover_preview = []
            self.view.update()

    def show_hover_preview(self):
        """Build and show the preview for the button the pointer is on (if it still is)."""
        lines = self.hover_lines(self._hover_label) if self._hover_label else []
        self.view.hover_preview = lines
        self.view.update()

    # -- what each tool would do
    def hover_feature(self, label: str) -> Feature | None:
        """The step the tool behind `label` would start with for the current selection, or None."""
        name = tool_name(label)
        if self.mode != "model" or (self.doc.part is None and name not in ("extrude", "revolve")):
            return None
        v, mesh = self.view, self.doc.mesh
        if name in ("fillet", "chamfer"):
            if not v.sel_edges or mesh is None or v.sel_faces:
                return None
            mids = [tuple(map(float, mesh.edges[i].mid)) for i in sorted(v.sel_edges) if 0 <= i < len(mesh.edges)]
            if name == "fillet":
                return Feature("fillet", value=1.0, edges=mids, edge_dirs=self._fillet_edge_dirs(mids),
                               edge_refs=self._fillet_edge_refs(mids))
            return Feature("chamfer", value=1.0, edges=mids)
        faces = sorted(f for f in v.sel_faces if mesh is not None and 0 <= f < len(mesh.faces))
        if name == "push/pull" and len(faces) == 1 and not v.sel_edges:
            info = mesh.faces[faces[0]]
            if info.normal is None:
                return Feature("offset_face", value=1.0, ref_sigs=self._picked_face_sigs())
            return Feature("pushpull", value=5.0, face=(tuple(map(float, info.center)), tuple(map(float, info.normal))))
        if name in ("tilt", "tilt face") and len(faces) == 1 and mesh._face_shapes[faces[0]].geom_type.name == "PLANE":
            pivot = pivot_edge(mesh._face_shapes[faces[0]])
            if pivot is None:
                return None
            return Feature("tilt_face", value=5.0, ref_sigs=self._picked_face_sigs(),
                           edges=[tuple(map(float, tuple(pivot @ 0.5)))])
        flat = len(faces) == 1 and mesh._face_shapes[faces[0]].geom_type.name == "PLANE"
        if name in ("slide", "slide face") and flat:
            return Feature("slide_face", ref_sigs=self._picked_face_sigs(),
                           offset=(self.unit.snap * self.unit.mm * 5, 0.0, 0.0))
        if name in ("curve", "curve face") and flat:
            return Feature("curve_face", ref_sigs=self._picked_face_sigs(), axis="ball",
                           value=self.default_curve_radius(mesh._face_shapes[faces[0]]))
        if name in ("offset", "offset face") and faces:
            return Feature("offset_face", value=1.0, ref_sigs=self._picked_face_sigs())
        if name in ("thicken", "shell") and faces:
            return Feature(name, value=self._last_shell, ref_sigs=self._picked_face_sigs())
        if name in ("extrude", "cut", "revolve") and not faces and not v.sel_edges:
            i = self.region_sketch
            feats = self.doc.features
            if not 0 <= i < len(feats) or feats[i].kind != "sketch" or not feats[i].sketch.selected_regions():
                return None
            sk = feats[i].sketch
            chosen = sorted(sk.selected_regions())
            profiles = [list(next(p for p in sk.selection if sk.region_at(*p) == r)) for r in chosen]
            if name == "extrude":
                return Feature("extrude", sketch_ref=i, value=self._last_extrude, auto=True, profiles=profiles)
            if name == "cut":
                return Feature("extrude", sketch_ref=i, value=abs(self._last_extrude), cut=True, profiles=profiles,
                               flip=self.doc.cut_flips(i, self._last_extrude, profiles))
            return Feature("revolve", sketch_ref=i, value=360.0, axis="v", profiles=profiles)
        return None

    def hover_lines(self, label: str) -> list[np.ndarray]:
        """World polylines of the edges the tool would add, or [] (nothing to show, or it fails)."""
        f = self.hover_feature(label)
        if f is None:
            return []
        key = (tool_name(label), repr(f.to_dict()), id(self.doc.part))
        if key in self._hover_cache:
            return self._hover_cache[key]
        part = self.doc.part
        try:
            shape = self.doc._apply(part, f)
        except Exception:
            shape = None
        lines = [] if shape is None else new_edges(part, shape)
        self._hover_cache = {key: lines}  # (only the latest: the selection soon moves on)
        return lines


def _polyline(edge) -> np.ndarray:
    if edge.geom_type.name == "LINE":
        return np.array([tuple(edge @ 0), tuple(edge @ 1)], float)
    return np.array([tuple(edge @ t) for t in np.linspace(0, 1, SAMPLES)], float)


def new_edges(before, after) -> list[np.ndarray]:
    """Polylines of the edges of `after` that `before` doesn't have (matched by their middle and length)."""
    def key(e):
        return tuple(np.round(np.asarray(tuple(e @ 0.5), float), 4)), round(e.length, 4)

    old = set() if before is None else {key(e) for e in before.edges()}
    return [_polyline(e) for e in after.edges() if key(e) not in old]
