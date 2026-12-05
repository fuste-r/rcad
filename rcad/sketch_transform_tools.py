"""The sketch's Move (M) and Pattern (Shift+P) tools: settings-bar sessions over sketch_transform."""
from __future__ import annotations

import math

from .sketch_transform import (TransformError, centre_of, circular_pattern, item_points, linear_pattern,
                               transform)
from .tool_bar import Choice, Number


class SketchTransformMixin:
    """Mixed into MainWindow."""

    def _sketch_session_start(self):
        """Push an undo step and return (sketch, index, put_back) for a session that rebuilds its
        result from the sketch as it was at the start on every change."""
        self._settle_session()
        sk, index = self.sketch, self.sketch_index
        self._push_sketch_undo()
        snapshot = sk.to_dict()

        def put_back():
            self._sketch_restoring = True
            try:
                self._restore_sketch(snapshot, index)
            finally:
                self._sketch_restoring = False

        def restore():
            put_back()
            stack = self._sketch_undo.get(index)
            if stack:
                stack.pop()  # the snapshot taken when the session started
            sk.version += 1
            self.sketcher.solve()

        return sk, put_back, restore

    # -- move, rotate, scale
    def move_sketch_selection(self):
        """M: move, turn and scale the selected sketch items about their middle, previewed live."""
        if self.mode != "sketch":
            return
        items = {(k, i) for k, i in self.view.sketch_sel if k in "plcas"}
        if not items:
            self.statusBar().showMessage("Select sketch items to move, turn or scale.", 6000)
            return
        sk, put_back, restore = self._sketch_session_start()
        pts = item_points(sk, items)
        centre = centre_of(sk, pts)
        note = {"dropped": []}

        def preview(values):
            put_back()
            try:
                note["dropped"] = transform(sk, items, values["dx"], values["dy"], values["angle"],
                                            values["scale"], centre)
            except TransformError as e:
                return f"Can't move: {e}"
            want = {p: list(sk.points[p]) for p in pts}
            sk.version += 1
            if not self.sketcher.solve():
                return f"Can't solve the sketch ({sk.status})"
            size = max(1.0, *(abs(x) for p in pts for x in sk.points[p]))
            if any(math.dist(sk.points[p], want[p]) > 1e-6 * size for p in pts):
                return "Held back by constraints to the rest of the sketch"
            self.view.sketch_sel = set(items)
            return None

        def done():
            if note["dropped"]:
                self.statusBar().showMessage(
                    "Removed after turning: " + ", ".join(sorted(set(note["dropped"]))) + ".", 6000)
            self._update_regions()

        bar = [Number("dx", "ΔX", 0.0), Number("dy", "ΔY", 0.0),
               Number("angle", "Angle", 0.0, "angle", lo=-360, hi=360),
               Number("scale", "Scale", 1.0, "ratio", lo=1e-3, hi=1e3)]
        self._open_session("Move", bar, preview, lambda: None, restore, done)

    # -- patterns
    def pattern_sketch_selection(self):
        """Shift+P: copies of the selected sketch items in a row (Linear) or round a point (Circular:
        the one point selected on its own, else the origin), tied to the original."""
        if self.mode != "sketch":
            return
        sel = {(k, i) for k, i in self.view.sketch_sel if k in "plcas"}
        curves = {(k, i) for k, i in sel if k != "p"}
        used = set(item_points(self.sketch, curves))
        lone = sorted(i for k, i in sel if k == "p" and i not in used)
        if not curves and not lone:
            self.statusBar().showMessage("Select sketch items to pattern.", 6000)
            return
        centre = lone[0] if len(lone) == 1 and curves else None
        sk, put_back, restore = self._sketch_session_start()
        last = dict(self._last_pattern)
        if centre is not None:
            last["type"] = "circular"

        def preview(values):
            put_back()
            linear = values["type"] == "linear"
            self.tool_bar.show_item("spacing", linear)
            self.tool_bar.show_item("direction", linear)
            self.tool_bar.show_item("total", not linear)
            items = sel if linear or centre is None else sel - {("p", centre)}
            try:
                if linear:
                    linear_pattern(sk, items, values["count"], values["spacing"], values["direction"])
                else:
                    circular_pattern(sk, items, values["count"], values["total"], centre)
            except TransformError as e:
                sk.solve()
                self._update_regions()
                return f"Can't pattern: {e}"
            last.update(values)
            if not self.sketcher.solve():
                return f"Can't solve the sketch ({sk.status})"
            return None

        def done():
            self._last_pattern = last
            self.view.sketch_sel.clear()
            self._update_regions()

        types = [("linear", "Linear"), ("circular", "Circular")]
        bar = [Choice("type", "Type", types, last["type"]),
               Number("count", "Count", last["count"], "count", lo=2, hi=200),
               Number("spacing", "Spacing", last["spacing"], lo=1e-6, hi=1e5),
               Number("direction", "Direction", last["direction"], "angle", lo=-360, hi=360),
               Number("total", "Angle", last["total"], "angle", lo=-360, hi=360)]
        self._open_session("Pattern", bar, preview, lambda: None, restore, done)
