"""The sketch's Chamfer (Shift+G): bevel the selected corners (points, or lines meeting there; a
whole outline does every corner) with the settings bar open: equal distances, two distances, or a
distance and an angle. With nothing selected, pick the tool and click corners."""
from __future__ import annotations

from . import sketch_shapes
from .tool_bar import Choice, Number

MODES = [("equal", "Equal"), ("two", "Two distances"), ("angle", "Distance + angle")]


class ChamferToolMixin:
    """Mixed into MainWindow."""

    _last_chamfer = {"mode": "equal", "d1": 2.0, "d2": 2.0, "angle": 45.0}

    def _selected_corners(self) -> list[int]:
        """Corners the sketch selection names: selected points, and points where two selected lines
        meet (only two lines ending there)."""
        sk, sel = self.sketch, self.view.sketch_sel
        lines = [i for k, i in sel if k == "l"]
        out = {i for k, i in sel if k == "p"}
        ends: dict = {}
        for i in lines:
            for p in sk.lines[i]:
                ends[p] = ends.get(p, 0) + 1
        out |= {p for p, n in ends.items() if n == 2}
        return sorted(p for p in out if len(sketch_shapes.corner_lines(sk, p)) == 2)

    def sketch_chamfer(self):
        """Chamfer the selected corners; with none selected, pick the tool and click corners."""
        if self.mode != "sketch":
            return
        corners = self._selected_corners()
        if not corners:
            self.set_tool("chamfer")
            self.statusBar().showMessage("Click a corner where two lines meet to bevel it.", 6000)
            return
        self._chamfer_corners(corners)

    def _chamfer_corners(self, corners: list[int]):
        sk, put_back, restore = self._sketch_session_start()
        last = dict(self._last_chamfer)

        def preview(values):
            put_back()
            mode = values["mode"]
            self.tool_bar.show_item("d2", mode == "two")
            self.tool_bar.show_item("angle", mode == "angle")
            self.tool_bar.show_item("swap", mode != "equal")
            swap = values["swap"] == "yes"
            try:
                for p in corners:
                    if mode == "equal":
                        d1 = d2 = values["d1"]
                    elif mode == "two":
                        d1, d2 = (values["d2"], values["d1"]) if swap else (values["d1"], values["d2"])
                    else:
                        d1, d2 = sketch_shapes.chamfer_sizes(sk, p, values["d1"], values["angle"], swap)
                    sketch_shapes.chamfer(sk, p, d1, d2)
            except ValueError as e:
                put_back()  # none of it, rather than some corners
                sk.version += 1
                self._update_regions()
                return f"Can't bevel {'this corner' if len(corners) == 1 else 'these corners'}: {e}"
            last.update(values)
            self.view.sketch_sel.clear()
            if not self.sketcher.solve():
                return f"Can't solve the sketch with it ({sk.status})"
            return None

        def done():
            type(self)._last_chamfer = last
            n = len(corners)
            self.statusBar().showMessage(
                f"Bevelled {n} corner{'s' if n != 1 else ''}; the distances stay as dimensions to edit.", 6000)

        bar = [Choice("mode", "Type", MODES, last["mode"]),
               Number("d1", "Distance", last["d1"], lo=1e-6, hi=1e5),
               Number("d2", "Other", last["d2"], lo=1e-6, hi=1e5),
               Number("angle", "Angle", last["angle"], "angle", lo=0.01, hi=179.99),
               Choice("swap", "Sides", [("no", "As is"), ("yes", "Swapped")], last.get("swap", "no"))]
        self._open_session("Chamfer", bar, preview, lambda: None, restore, done)
