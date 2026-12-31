"""⚖ Mass: every body's material, density, volume and mass, and the mass, centre of gravity and moments
of inertia of them all together (the whole assembly) or of the selected bodies. A body's density can
be typed in the table: it is kept with the project (instead of its material's) and undone like any
change. The window follows the model while it is open. See mass.py for the units.

Show centre of gravity marks it in the view (of the selected bodies, or of them all) while the window
is open; 📤 Parts list (CSV)… writes the bill of materials, alike bodies counted together as on a
drawing's parts list, for a spreadsheet."""
from __future__ import annotations

import csv
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import drawing, mass, windows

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


def bill_of_materials(doc, unit) -> list[dict]:
    """The parts of the model, alike bodies (same shape, size and material) as one item:
    [{"item", "name", "qty", "material", "density", "volume" (each), "grams" (each)}] (see drawing.parts_list)."""
    part = doc.part
    if part is None:
        return []
    looks = doc.body_looks()
    bodies = []
    for b, s in enumerate(part.solids()):
        look = looks.get(b, {})
        rho = mass.density(look, doc.materials)
        vol = float(s.volume)
        bodies.append({"name": look.get("name") or f"Body {b + 1}", "material": mass.material_name(look, doc.materials),
                       "mass": mass.fmt_mass(vol * rho / 1000, unit), "solid": s, "density": rho, "volume": vol,
                       "grams": vol * rho / 1000})
    return drawing.parts_list(bodies)


def write_csv(path: str, items: list[dict], unit) -> None:
    """The bill of materials as CSV (UTF-8): a row an item, then the total mass. Volumes and masses in
    mm³ and g, or in³ and lb with inches."""
    inch = unit.name == "in"
    vol_k, mass_k = (25.4 ** 3, mass.LB) if inch else (1.0, 1.0)
    v_unit, m_unit = ("in³", "lb") if inch else ("mm³", "g")
    total = 0.0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["Item", "Name", "Quantity", "Material", "Density (g/cm³)", f"Volume each ({v_unit})",
                      f"Mass each ({m_unit})", f"Mass ({m_unit})"])
        for p in items:
            each = p["grams"] / mass_k
            total += each * p["qty"]
            out.writerow([p["item"], p["name"], p["qty"], p["material"], f"{p['density']:g}",
                          f"{p['volume'] / vol_k:.6g}", f"{each:.6g}", f"{each * p['qty']:.6g}"])
        out.writerow(["", "Total", sum(p["qty"] for p in items), "", "", "", "", f"{total:.6g}"])


class MassTool:
    """The ⚖ Mass window of one main window (`win.mass_tool`)."""

    def __init__(self, win):
        self.win = win
        self.dialog: QDialog | None = None
        self.table: QTableWidget | None = None
        self.total: QLabel | None = None
        self.centre = None  # the centre of gravity of what the window shows the total of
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
        self._mark()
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
                              "to go back to the material's. Material… sets the material.")
        lay.addWidget(self.table)
        self.total = QLabel(d)
        self.total.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.total.setWordWrap(True)
        lay.addWidget(self.total)
        row = QHBoxLayout()
        self.show_cog = QCheckBox("Show centre of gravity", d)
        self.show_cog.setToolTip("Mark the centre of gravity in the view (of the selected bodies, or of them all)")
        self.show_cog.toggled.connect(lambda _on: self._mark())
        row.addWidget(self.show_cog)
        csv_button = QPushButton("📤 Parts list (CSV)…", d)
        csv_button.setToolTip("The bill of materials as a spreadsheet file: item, name, quantity, material, "
                              "density, volume and mass")
        csv_button.clicked.connect(lambda: self.export_csv())
        row.addWidget(csv_button)
        row.addStretch(1)
        d.finished.connect(lambda _r: self._unmark())
        close = QPushButton("Close", d)
        close.clicked.connect(d.close)
        row.addWidget(close)
        lay.addLayout(row)
        windows.dress(d)
        d.resize(620, 400)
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
        self.centre = part["total"].centre if part["total"] is not None else None
        self._mark()

    def _mark(self):
        """The centre of gravity in the view, when asked for."""
        view = self.win.view
        on = self.dialog is not None and self.show_cog.isChecked() and self.dialog.isVisible()
        view.cog = self.centre if on and self.centre is not None else None
        view.update()

    def _unmark(self):
        self.win.view.cog = None
        self.win.view.update()

    def export_csv(self, path: str | None = None) -> str | None:
        """Write the bill of materials (asking where, unless path is given); its path, or None."""
        win = self.win
        items = bill_of_materials(win.doc, win.unit)
        if not items:
            return None
        if path is None:
            base = os.path.splitext(os.path.basename(win.path))[0] if win.path else "parts"
            start = os.path.join(os.path.dirname(win.path or ""), f"{base} parts.csv")
            path, _ = QFileDialog.getSaveFileName(self.dialog or win, "Parts list", start, "CSV (*.csv)")
            if not path:
                return None
            if not path.lower().endswith(".csv"):
                path += ".csv"
        try:
            write_csv(path, items, win.unit)
        except OSError as e:
            win.statusBar().showMessage(f"Can't write {os.path.basename(path)}: {e}", 6000)
            return None
        win.statusBar().showMessage(f"Wrote {os.path.basename(path)}: {len(items)} items.", 5000)
        return path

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
