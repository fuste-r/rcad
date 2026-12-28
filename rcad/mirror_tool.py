"""The sketch's Mirror (Shift+M): click the mirror line, then what to mirror. Each thing clicked shows
its mirror image straight away (click it again to drop it); the Mirror button, Enter or going on to another tool
adds the images, held symmetric to the originals, and Esc drops them.

An object of its own (MainWindow.mirror_tool) that reaches the window (the sketch, its undo history,
the view) through `win`. What is picked is kept apart from the selection, so the selection's keys
(Delete, H, V...) don't act on it."""
from __future__ import annotations

import math

import numpy as np

from .sketch import reflect_point_across_line
from .sketch_transform import mirror, on_mirror_line

NAMES = {"p": "point", "l": "line", "c": "circle", "a": "arc", "s": "spline", "e": "ellipse"}
ASK_LINE = "Mirror: click the line to mirror across."
ASK_ITEMS = "Now click what to mirror (again to drop it); Enter or the Mirror button adds it, Esc cancels."


class MirrorTool:
    """The mirror line and items picked so far (see the module's docstring)."""

    def __init__(self, win):
        self.win = win
        self.axis: int | None = None  # the mirror line
        self.items: list[tuple[str, int]] = []  # what to mirror, in the order clicked
        self._sketch = None  # the sketch they are in

    @property
    def picking(self) -> bool:
        return self.axis is not None

    def start(self, axis: int | None = None):
        """Pick the tool, with its mirror line if that is known already."""
        self.win.set_tool("mirror")
        if axis is not None:
            self._set_axis(axis)

    def reset(self):
        """Forget the mirror line and the items."""
        if not self.picking:
            return
        self.axis, self.items, self._sketch = None, [], None
        self.win.view.tool_sel = set()
        self.win.view.preview = []
        self.win.selector._refresh_quick()
        self.win.view.update()

    def click(self, x, y):
        self.pick(self.win.view.pick_sketch(x, y))

    def pick(self, hit):
        """A click on hit, (kind, index) or None: the mirror line first, then what to mirror."""
        win = self.win
        if not self.picking:
            if hit is None or hit[0] != "l":
                win.statusBar().showMessage(ASK_LINE, 6000)
                return
            self._set_axis(hit[1])
            return
        if hit is None:
            return  # a click that missed keeps what is picked
        if hit == ("l", self.axis):
            win.statusBar().showMessage("That is the mirror line. " + ASK_ITEMS, 6000)
        elif hit[0] not in NAMES:
            win.statusBar().showMessage("Text and images can't be mirrored.", 6000)
        elif hit in self.items:
            self.items.remove(hit)
            self._changed()
        elif on_mirror_line(win.sketch, hit, self.axis):
            win.statusBar().showMessage(f"That {NAMES[hit[0]]} is its own mirror image.", 6000)
        else:
            self.items.append(hit)
            self._changed()

    def _set_axis(self, line: int):
        self.axis, self.items, self._sketch = line, [], self.win.sketch
        self._changed()

    def undo_pick(self) -> bool:
        """Ctrl+Z while picking: the last item goes, then the mirror line. False if nothing was picked."""
        if not self.picking:
            return False
        if self.items:
            self.items.pop()
            self._changed()
        else:
            self.reset()
            self.win.statusBar().showMessage(ASK_LINE, 6000)
        return True

    def _changed(self):
        self.refresh()
        n = len(self.items)
        self.win.statusBar().showMessage(f"{n} to mirror. Enter or the Mirror button adds {'it' if n == 1 else 'them'}, "
                                         "Esc cancels." if n else ASK_ITEMS, 0)
        self.win.selector._refresh_quick()

    def refresh(self):
        """Highlight what is picked and draw its mirror images."""
        if not self.picking:
            return
        win = self.win
        sk = self._sketch
        a, b = (sk.points[p] for p in sk.lines[self.axis])
        win.view.tool_sel = {("l", self.axis), *self.items}
        win.view.preview = [np.array([sk.plane.to3d(*reflect_point_across_line(q, a, b)) for q in self._outline(it)],
                                     float) for it in self.items]
        win.view.update()

    def _outline(self, item) -> list:
        """The points along an item (a point: a small square round it)."""
        sk = self._sketch
        k, i = item
        if k == "p":
            u, v = sk.points[i]
            h = self._pixel() * 4
            return [(u + du, v + dv) for du, dv in ((-h, -h), (h, -h), (h, h), (-h, h), (-h, -h))]
        if k == "l":
            return [sk.points[p] for p in sk.lines[i]]
        if k == "c":
            c, r = sk.circles[i]
            u, v = sk.points[c]
            return [(u + r * math.cos(t), v + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 97)]
        return {"a": sk.arc_polyline, "s": sk.spline_polyline, "e": sk.ellipse_polyline}[k](i)

    def _pixel(self) -> float:
        """The size of a screen pixel on the sketch (mm)."""
        v = self.win.view
        x, y = v.width() / 2, v.height() / 2
        p, q = v.sketch_uv(x, y), v.sketch_uv(x + 1, y)
        return math.dist(p, q) if p is not None and q is not None else 0.1

    def quick_spec(self):
        """The ✓ button beside the last mirror image (as Selection._quick_spec gives them), or None."""
        if not self.items or not self.win.view.preview:
            return None
        poly = self.win.view.preview[-1]
        return (("mirror", self.axis, tuple(self.items)), poly[len(poly) // 2],
                [("✓ Mirror", self.accept, "Add the mirror images (Enter)")], [],
                ("✕", self.win.cancel, "Drop them (Esc)"))

    def accept(self) -> bool:
        """Enter or ✓: add the images and go back to Select. If the sketch can't take them, what was
        picked stays, to change."""
        if not self.items:
            self.win.statusBar().showMessage(ASK_ITEMS if self.picking else ASK_LINE, 6000)
            return False
        axis, items = self.axis, list(self.items)
        done = self.finish()
        said = self.win.statusBar().currentMessage()
        if not done:
            self._set_axis(axis)
            self.items = items
            self._changed()
            self.win.statusBar().showMessage(said, 8000)
            return False
        self.win.set_tool("select")
        self.win.statusBar().showMessage(said, 8000)
        return True

    def finish(self) -> bool:
        """Add the mirror images of what is picked (nothing picked: just forget the line). If the
        sketch can't be solved with them, it is put back as it was."""
        win = self.win
        sk, axis, items = self._sketch, self.axis, list(self.items)
        self.reset()
        if not items or win.mode != "sketch" or not any(f.kind == "sketch" and f.sketch is sk
                                                        for f in win.doc.features):  # (another document)
            return False
        win._push_sketch_undo()
        before = sk.to_dict()
        extra = mirror(sk, items, axis)
        sk.variables = win.doc.variables
        if not sk.solve():
            why = sk.status
            win._restore_sketch(before, win.sketch_index)
            win._sketch_undo.get(win.sketch_index, [None]).pop()  # nothing changed: no undo step
            win.statusBar().showMessage(f"Can't mirror: the sketch can't be solved with it ({why}).", 8000)
            return False
        win.sketcher.auto_constrain(extra)
        sk.version += 1
        win.sketcher.solve()
        win.statusBar().showMessage(f"Mirrored {len(items)} item{'s' if len(items) != 1 else ''}.", 6000)
        return True
