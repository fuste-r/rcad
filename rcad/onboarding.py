"""A gentle start: a new, empty project opens drawing in a sketch on the XY plane, looking straight
down, with Line picked. Leaving a sketch swings the view round to a three-quarter view so the shape
is seen in 3D; the starting sketch is dropped again if nothing was drawn in it."""
from __future__ import annotations

import numpy as np

from . import viewcube


class OnboardingMixin:
    """Mixed into MainWindow."""

    _starter_sketch: int | None = None

    def start_fresh(self) -> bool:
        """In an empty, unsaved project: open a sketch on XY with the Line tool. Returns whether it did."""
        if self.doc.features or self.mode != "model" or self.path is not None:
            return False
        self.plane_combo.setCurrentText("XY")
        self.new_sketch()
        self._starter_sketch = self.sketch_index
        self._undo.clear()  # (nothing before it to go back to)
        self.set_tool("line")
        self.mark_dirty(False)
        self.statusBar().showMessage(
            "Draw your first shape: click to place points (Line), or R rectangle, C circle. "
            "E extrudes it once it's closed; ✓ Exit sketch leaves. New here? Tools → 🎓 Tutorials… walks "
            "through a first part and each of the main tools.", 15000)
        return True

    def _leaving_sketch(self) -> tuple[bool, bool]:
        """Before leaving the sketch: (drop it, as the untouched starting sketch; swing the view,
        as it is looking straight at the sketch)."""
        sk = self.sketch
        drop = (self.sketch_index == self._starter_sketch and not sk.points and not sk.projected)
        self._starter_sketch = None
        face_on = abs(float(np.dot(self.view.camera.back, sk.plane.normal)) - 1) < 1e-6
        return drop, face_on

    def _after_leaving_sketch(self, index: int, drop: bool, face_on: bool):
        if drop and index < len(self.doc.features):
            self.doc.delete(index)
            self._undo.clear()
            self.statusBar().showMessage("Left the empty sketch (it was removed).", 5000)
        if face_on:
            self.view.swing_to(*viewcube.view_for("Top-Front-Right"))
