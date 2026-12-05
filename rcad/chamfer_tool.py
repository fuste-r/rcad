"""The sketch's Chamfer (Shift+G): bevel the selected corners (points, or lines meeting there; a
whole outline does every corner) with the settings bar open: equal distances, two distances, or a
distance and an angle. With nothing selected, pick the tool and click corners.

An object of its own (MainWindow.chamfer_tool) that remembers the last settings and reaches the window
through `win`."""
from __future__ import annotations

from . import sketch_shapes
from .tool_bar import Choice, Number

MODES = [("equal", "Equal"), ("two", "Two distances"), ("angle", "Distance + angle")]


class ChamferTool:
    """Bevelling sketch corners (see the module's docstring)."""

    def __init__(self, win):
        self.win = win
        self.last = {"mode": "equal", "d1": 2.0, "d2": 2.0, "angle": 45.0}  # the settings used last

    def selected_corners(self) -> list[int]:
        """Corners the sketch selection names: selected points, and points where two selected lines
        meet (only two lines ending there)."""
        sk, sel = self.win.sketch, self.win.view.sketch_sel
        lines = [i for k, i in sel if k == "l"]
        out = {i for k, i in sel if k == "p"}
        ends: dict = {}
        for i in lines:
            for p in sk.lines[i]:
                ends[p] = ends.get(p, 0) + 1
        out |= {p for p, n in ends.items() if n == 2}
        return sorted(p for p in out if len(sketch_shapes.corner_lines(sk, p)) == 2)

    def start(self):
        """Chamfer the selected corners; with none selected, pick the tool and click corners."""
        win = self.win
        if win.mode != "sketch":
            return
        corners = self.selected_corners()
        if not corners:
            win.set_tool("chamfer")
            win.statusBar().showMessage("Click a corner where two lines meet to bevel it.", 6000)
            return
        self.bevel(corners)

    def bevel(self, corners: list[int]):
        """The settings bar for bevelling these corners, previewed as it changes."""
        win = self.win
        sk, put_back, restore = win._sketch_session_start()
        last = dict(self.last)

        def preview(values):
            put_back()
            mode = values["mode"]
            win.tool_bar.show_item("d2", mode == "two")
            win.tool_bar.show_item("angle", mode == "angle")
            win.tool_bar.show_item("swap", mode != "equal")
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
                win._update_regions()
                return f"Can't bevel {'this corner' if len(corners) == 1 else 'these corners'}: {e}"
            last.update(values)
            win.view.sketch_sel.clear()
            if not win.sketcher.solve():
                return f"Can't solve the sketch with it ({sk.status})"
            return None

        def done():
            self.last = last
            n = len(corners)
            win.statusBar().showMessage(
                f"Bevelled {n} corner{'s' if n != 1 else ''}; the distances stay as dimensions to edit.", 6000)

        bar = [Choice("mode", "Type", MODES, last["mode"]),
               Number("d1", "Distance", last["d1"], lo=1e-6, hi=1e5),
               Number("d2", "Other", last["d2"], lo=1e-6, hi=1e5),
               Number("angle", "Angle", last["angle"], "angle", lo=0.01, hi=179.99),
               Choice("swap", "Sides", [("no", "As is"), ("yes", "Swapped")], last.get("swap", "no"))]
        win._open_session("Chamfer", bar, preview, lambda: None, restore, done)
