"""Body colours, see-through bodies, and isolating bodies. Colours are part of the project (and of
undo); isolating is only how the model is viewed, and Esc ends it."""
from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog

from . import refs

SEE_THROUGH = 0.35  # the opacity of a see-through body
PALETTE = ["#d9534f", "#f0ad4e", "#f2d64b", "#5cb85c", "#3fb6a8", "#4a90d9", "#8e6bd1", "#d46aa8",
           "#8c8c8c", "#3a3a3a", "#e8e8e8", "#a0704a"]


class LooksMixin:
    """Mixed into MainWindow."""

    isolated: list | None = None  # body signatures shown while isolating; None: every body shows

    def body_look_tools(self, bodies: list[int]) -> list:
        """The bodies' entries for the ⋯ menu and the right-click menu."""
        looks = self.doc.body_looks()
        clear = bool(bodies) and all(looks.get(b, {}).get("alpha", 1.0) < 1.0 for b in bodies)
        tools = [("🎨 Colour…", self.colour_bodies, "Give the selected bodies a colour (saved with the project)"),
                 ("● Opaque" if clear else "◐ See-through", self.toggle_see_through,
                  "Make the selected bodies solid again" if clear else
                  "Make the selected bodies see-through, to work on what is behind them")]
        if self.isolated is None:
            tools.append(("◎ Isolate", self.isolate_bodies, "Show only the selected bodies (Esc shows all again)"))
        else:
            tools.append(("◎ Show all", self.show_all_bodies, "Show every body again (Esc)"))
        if any(b in looks for b in bodies):
            tools.append(("↺ Default look", self.default_look, "Back to the usual colour, solid"))
        return tools

    def _change_looks(self, **change):
        bodies = self._selected_bodies()
        if not bodies or self.doc.part is None:
            return
        self._push_undo()
        for b in bodies:
            self.doc.set_look(b, **change)
        self.mark_dirty()
        self.refresh_looks()
        self._update_regions()

    def colour_bodies(self):
        bodies = self._selected_bodies()
        if not bodies:
            return
        for k, c in enumerate(PALETTE):
            QColorDialog.setCustomColor(k, QColor(c))
        now = self.doc.body_looks().get(bodies[0], {}).get("color")
        start = QColor.fromRgbF(*now) if now else QColor(PALETTE[5])
        c = QColorDialog.getColor(start, self, "Body colour")
        if not c.isValid():
            return
        self._change_looks(color=[round(c.redF(), 4), round(c.greenF(), 4), round(c.blueF(), 4)])

    def toggle_see_through(self):
        bodies = self._selected_bodies() or []
        looks = self.doc.body_looks()
        clear = bool(bodies) and all(looks.get(b, {}).get("alpha", 1.0) < 1.0 for b in bodies)
        self._change_looks(alpha=1.0 if clear else SEE_THROUGH)

    def default_look(self):
        self._change_looks(color=None, alpha=1.0)

    def isolate_bodies(self):
        bodies = self._selected_bodies()
        if not bodies:
            return
        solids = self.doc.part.solids()
        self.isolated = [refs.body_signature(solids[b]) for b in bodies]
        self.refresh_looks()
        self._update_regions()
        self.statusBar().showMessage("Showing only the selected bodies. Esc (or ◎ Show all) shows every body.", 8000)

    def show_all_bodies(self):
        if self.isolated is None:
            return
        self.isolated = None
        self.refresh_looks()
        self._update_regions()

    def _isolated_bodies(self) -> set[int] | None:
        """The bodies shown while isolating (found again after a rebuild), or None for all."""
        if self.isolated is None or self.doc.part is None:
            return None
        solids = self.doc.part.solids()
        scale = max(float(self.doc.part.bounding_box().diagonal), 1e-6)
        found = {self.doc._find_body(solids, sig, scale) for sig in self.isolated} - {None}
        if not found:
            self.isolated = None  # they are gone: show everything
            return None
        self.isolated = [refs.body_signature(solids[b]) for b in sorted(found)]  # follow them
        return found

    def refresh_looks(self):
        """Give the view the bodies' colours and what isolating hides."""
        shown = self._isolated_bodies()
        n = len(self.doc.part.solids()) if self.doc.part is not None else 0
        hidden = set() if shown is None else set(range(n)) - shown
        hidden |= {b for b, look in self.doc.body_looks().items() if look.get("hidden")}  # hidden in Items
        v = self.view
        if hidden:  # a hidden body can't stay selected
            m = self.doc.mesh
            v.sel_faces = {f for f in v.sel_faces if m.face_body[f] not in hidden}
            v.sel_edges = {e for e in v.sel_edges if m.edge_body[e] not in hidden}
        v.set_looks(self.doc.body_looks(), hidden)
        if hasattr(self, "items_tree"):
            self.refresh_items()
