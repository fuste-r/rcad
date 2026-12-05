"""The sketch's Split (Shift+T): break curves into pieces without removing any of them. With curves
selected, each is split wherever other curves cross it; with the tool picked, a click splits a line,
arc or open spline at that spot (at a crossing or point there, if there is one) and a circle or
closed spline at every crossing. The pieces stay in line (on the same circle)."""
from __future__ import annotations

import math

import numpy as np

from .trim import split, split_everywhere, split_spots

SPLIT_KINDS = ("l", "a", "c", "s")


class SplitToolMixin:
    """Mixed into MainWindow."""

    def sketch_split(self):
        """Split the selected curves where others cross them; with none selected, pick the tool."""
        if self.mode != "sketch":
            return
        items = sorted(((k, i) for k, i in self.view.sketch_sel if k in SPLIT_KINDS), key=lambda x: -x[1])
        if not items:
            self.set_tool("split")
            self.statusBar().showMessage("Click a curve to split it there (a circle splits where others cross it).", 6000)
            return
        self._push_sketch_undo()
        if not self._split(items):
            self._sketch_undo.get(self.sketch_index, [None]).pop()  # nothing changed: no undo step

    def _splittable(self, items, most=20) -> bool:
        """Does another curve cross any of items (so Split has somewhere to split it)?"""
        for k, i in list(items)[:most]:
            if k in SPLIT_KINDS:
                try:
                    split_everywhere(self.sketch, k, i)
                    return True
                except (ValueError, IndexError):
                    pass
        return False

    def _split_click(self, uv, tol) -> bool:
        try:
            spot = split_spots(self.sketch, uv, tol)
        except ValueError as e:
            self.statusBar().showMessage(f"Can't split it: {e}.", 6000)
            return False
        if spot is None:
            self.statusBar().showMessage("Nothing to split here: point at a line, arc, circle or spline.", 4000)
            return False
        return self._split([spot])

    def _split(self, spots) -> bool:
        """Split each of spots: (kind, index, cuts), or (kind, index) for everywhere others cross it.
        Each is worked out afresh as it comes (highest index first, as splitting a circle or spline
        renumbers the ones after it). If the sketch can't be solved afterwards, nothing is split."""
        sk = self.sketch
        snapshot = sk.to_dict()
        dropped, pieces, skipped = [], 0, []
        for spot in spots:
            kind, i = spot[:2]
            try:
                at = spot[2] if len(spot) > 2 else split_everywhere(sk, kind, i)
                closed = kind == "c" or (kind == "s" and sk.spline_closed(i))
                result = split(sk, kind, i, at)
            except ValueError as e:
                skipped.append(str(e))
                continue
            self.sketcher.auto_constrain(result.keep)
            dropped += result.dropped
            pieces += len(at) + (0 if closed else 1)
        self.sketcher.show_trim([])
        if not pieces:
            why = skipped[0] if skipped else "there is nowhere to split it"
            self.statusBar().showMessage(f"Can't split {'it' if len(spots) == 1 else 'them'}: {why}.", 6000)
            return False
        if not sk.solve():
            self._restore_sketch(snapshot, self.sketch_index)
            self.statusBar().showMessage(f"Split undone: the sketch can't be solved after it ({sk.status}).", 8000)
            return False
        self.view.sketch_sel.clear()
        msg = f"Split into {pieces} pieces."
        if skipped:
            msg += f" {len(skipped)} left whole ({skipped[0]})."
        if dropped:
            names = sorted({self.CONSTRAINT_LABELS.get(k, k.replace('_', ' ').capitalize()) for k in dropped})
            msg += " Removed constraints that no longer applied: " + ", ".join(names) + "."
        self.sketcher.solve()
        self.statusBar().showMessage(msg, 8000)
        return True

    def _split_preview(self, uv, tol):
        """Mark where a click would split (little squares)."""
        try:
            spot = None if uv is None else split_spots(self.sketch, uv, tol)
        except ValueError:
            spot = None
        pl = self.sketch.plane
        h = tol * 0.6
        marks = []
        for c in (spot[2] if spot else []):
            u, v = c.uv
            marks.append(np.array([pl.to3d(u + du, v + dv) for du, dv in
                                   ((-h, -h), (h, -h), (h, h), (-h, h), (-h, -h))]))
        self.view.trim_preview = marks
        self.view.update()
