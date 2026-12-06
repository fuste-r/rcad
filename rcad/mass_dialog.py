"""⚖ Mass: every body's material, density, volume and mass, and the mass, centre of gravity and moments
of inertia of them all together (the whole assembly) or of the selected bodies. A body's density can
be typed in the table: it is kept with the project (instead of its material's) and undone like any
change. The window follows the model while it is open. See mass.py for the units."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import mass

COLUMNS = ["Body", "Material", "Density g/cm³", "Volume", "Mass"]


def report(doc, unit, bodies=None) -> dict:
    """{"rows": [(body, name, material, density, volume text, mass text)], "total": Props or None,
    "lines": what the total comes to} for these bodies (all when None)."""
    part = doc.part
    if part is None or not part.solids():
        return {"rows": [], "total": None, "lines": []}
    solids, looks = part.solids(), doc.body_looks()
    each, total = mass.of_bodies(solids, looks, bodies, doc.materials)
    rows = []
    for b, p in each:
        look = looks.get(b, {})
        vol = f"{round(p.volume / unit.mm ** 3, unit.decimals):g} {unit.name}³"
        rows.append((b, look.get("name") or f"Body {b + 1}", mass.material_name(look, doc.materials),
                     mass.density(look, doc.materials), vol,
                     mass.fmt_mass(p.mass, unit)))
    return {"rows": rows, "total": total, "lines": mass.summary(total, unit) if total is not None else []}


class MassTool:
    """The ⚖ Mass window of one main window (`win.mass_tool`)."""

    def __init__(self, win):
        self.win = win
        self.dialog: QDialog | None = None
        self.table: QTableWidget | None = None
        self.total: QLabel | None = None
        self._filling = False

    def show(self):
        win = self.win
        win._settle_session()
        if win.doc.part is None or not win.doc.part.solids():
            win.statusBar().showMessage("Make a body first: ⚖ Mass weighs the model's bodies.", 4000)
            return None
        if self.dialog is None:
            self._build()
        self.refresh()
        self.dialog.show()
        self.dialog.raise_()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Mass properties")
        d.setWindowModality(Qt.NonModal)
        lay = QVBoxLayout(d)
        self.table = QTableWidget(0, len(COLUMNS), d)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._edited)
        self.table.setToolTip("Type a body's own density (g/cm³) to use instead of its material's; clear it "
                              "to go back to the material's. ✨ Material… sets the material.")
        lay.addWidget(self.table)
        self.total = QLabel(d)
        self.total.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.total.setWordWrap(True)
        lay.addWidget(self.total)
        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton("Close", d)
        close.clicked.connect(d.close)
        row.addWidget(close)
        lay.addLayout(row)
        d.resize(620, 360)
        self.dialog = d

    def selected(self) -> list[int] | None:
        """The selected bodies, or None (all of them)."""
        bodies = self.win._selected_bodies()
        return sorted(bodies) if bodies else None

    def refresh(self):
        """Fill the table again (after a rebuild, a new material or a new selection)."""
        if self.dialog is None:
            return
        win = self.win
        everything = report(win.doc, win.unit)
        picked = self.selected()
        self._filling = True
        try:
            self.table.setRowCount(len(everything["rows"]))
            for r, (b, name, material, rho, vol, grams) in enumerate(everything["rows"]):
                for c, text in enumerate([name, material, f"{rho:g}", vol, grams]):
                    item = QTableWidgetItem(text)
                    item.setData(Qt.UserRole, b)
                    if c != 2:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(r, c, item)
            self.table.resizeColumnsToContents()
        finally:
            self._filling = False
        part = report(win.doc, win.unit, picked) if picked else everything
        n = len(part["rows"])
        head = (f"The {n} selected bod{'y' if n == 1 else 'ies'}" if picked else
                f"All {n} bodies together" if n > 1 else "The body")
        self.total.setText(f"<b>{head}</b><br>" + "<br>".join(part["lines"]))

    def _edited(self, item: QTableWidgetItem):
        if self._filling or item.column() != 2:
            return
        b = item.data(Qt.UserRole)
        text = item.text().strip()
        try:
            rho = float(text) if text else None
        except ValueError:
            rho = -1.0
        if rho is not None and not 0 < rho < 100:
            self.win.statusBar().showMessage("A density is a number of g/cm³ above 0 (steel is 7.85).", 5000)
            self.refresh()
            return
        self.set_density(b, rho)

    def set_density(self, body: int, rho: float | None):
        """Give a body its own density (g/cm³), or None for its material's again. One undo step."""
        win = self.win
        if win.doc.part is None or not 0 <= body < len(win.doc.part.solids()):
            return
        win._push_undo()
        win.doc.set_look(body, density=rho)
        win.mark_dirty()
        win._refresh_tag()
        self.refresh()
