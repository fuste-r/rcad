"""The project's own materials: a name, a colour, a density, how shiny, and whether see-through. They
are kept with the project (Document.materials), listed in ✨ Material… under the built-in ones, drawn
like them, and weighed by ⚖ Mass and the parts list. ✨ Material… → Materials… opens a table of them
to add, change and remove; each change is one undo step. A body whose material is removed is drawn
and weighed as plastic."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import windows

COLUMNS = ["Name", "Colour", "Density g/cm³", "Shine 0–1", "See-through", "Bodies"]


def swatch(colour: QColor) -> QIcon:
    """A dab of the colour, for its cell."""
    pix = QPixmap(64, 32)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor(128, 128, 128, 120))
    p.setBrush(colour)
    p.drawRoundedRect(1, 1, 30, 14, 4, 4)
    p.end()
    return QIcon(pix)


class MaterialsTool:
    """The Materials window of one main window (`win.materials_tool`)."""

    def __init__(self, win):
        self.win = win
        self.dialog: QDialog | None = None
        self.table: QTableWidget | None = None
        self.note: QLabel | None = None
        self._filling = False

    def show(self):
        self.win._settle_session()
        if self.dialog is None:
            self._build()
        self.refresh()
        self.dialog.show()
        self.dialog.raise_()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Materials")
        d.setWindowModality(Qt.NonModal)
        lay = QVBoxLayout(d)
        self.note = QLabel(d)
        windows.quiet(self.note)
        lay.addWidget(self.note)
        self.table = QTableWidget(0, len(COLUMNS), d)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setIconSize(QSize(32, 16))
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._edited)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        for text, tip, slot in [("＋ New", "A new material of this project's own", lambda: self.new()),
                                ("✨ Give to selected", "Make the selected bodies of the picked material",
                                 self._give_picked),
                                ("🗑 Remove", "Remove the picked material (its bodies become plastic)", self._remove_picked)]:
            b = QPushButton(text, d)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close", d)
        close.clicked.connect(d.close)
        row.addWidget(close)
        lay.addLayout(row)
        windows.dress(d)
        d.resize(680, 340)
        self.dialog = d

    def used_by(self, key: str) -> list[int]:
        return sorted(b for b, look in self.win.doc.body_looks().items() if look.get("material") == key)

    def refresh(self):
        if self.dialog is None:
            return
        mats = self.win.doc.materials
        self._filling = True
        try:
            self.table.setRowCount(len(mats))
            for r, (key, m) in enumerate(mats.items()):
                cells = [QTableWidgetItem(m["name"]), QTableWidgetItem("" if m["color"] else "(the body's)"),
                         QTableWidgetItem(f"{m['density']:g}"), QTableWidgetItem(f"{m['shine']:g}"),
                         QTableWidgetItem(""), QTableWidgetItem(str(len(self.used_by(key))))]
                if m["color"]:
                    cells[1].setIcon(swatch(QColor.fromRgbF(*m["color"])))
                cells[1].setToolTip("Double-click to pick the colour")
                cells[4].setFlags((cells[4].flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                cells[4].setCheckState(Qt.Checked if m["clear"] else Qt.Unchecked)
                for c in (1, 5):
                    cells[c].setFlags(cells[c].flags() & ~Qt.ItemIsEditable)
                for c, item in enumerate(cells):
                    item.setData(Qt.UserRole, key)
                    self.table.setItem(r, c, item)
            self.table.resizeColumnsToContents()
        finally:
            self._filling = False
        self.note.setText("This project's own materials: Material… lists them under the built-in ones. Type in "
                          "a cell to change it; double-click a colour to pick another." if mats else
                          "No materials of this project's own yet: New makes one (its name, colour, density and "
                          "shine), and Material… then lists it.")

    # -- changes (each one undo step)
    def _change(self, edit):
        win = self.win
        before = win.doc.to_dict()
        edit(win.doc)
        win._undo.append(before)
        win._redo.clear()
        win.mark_dirty()
        win.refresh_looks()
        win._refresh_tag()
        self.refresh()

    def new(self, name: str = "", color=(0.55, 0.6, 0.7), density: float = 1.0, shine: float = 0.3,
            clear: bool = False) -> str:
        doc = self.win.doc
        if not name:
            k = len(doc.materials) + 1
            while any(m["name"] == f"Material {k}" for m in doc.materials.values()):
                k += 1
            name = f"Material {k}"
        made = []
        self._change(lambda doc: made.append(doc.add_material(name, color, density, shine, clear)))
        return made[0]

    def set(self, key: str, **change) -> bool:
        """Change a material: name, color ([r, g, b] or None for the body's own), density, shine, clear."""
        m = self.win.doc.materials.get(key)
        if m is None:
            return False
        if "density" in change and not 0 < float(change["density"]) < 100:
            self.win.statusBar().showMessage("A density is a number of g/cm³ above 0 (steel is 7.85).", 5000)
            self.refresh()
            return False
        if "shine" in change:
            change["shine"] = min(max(float(change["shine"]), 0.0), 1.0)
        self._change(lambda doc: doc.materials[key].update(change))
        return True

    def remove(self, key: str):
        if key in self.win.doc.materials:
            self._change(lambda doc: doc.materials.pop(key))

    def give(self, key: str):
        """Make the selected bodies of this material."""
        self.win.set_body_material(key)
        self.refresh()

    def _picked(self) -> str | None:
        item = self.table.item(self.table.currentRow(), 0) if self.table is not None else None
        return item.data(Qt.UserRole) if item is not None else None

    def _give_picked(self):
        key = self._picked()
        if key:
            self.give(key)

    def _remove_picked(self):
        key = self._picked()
        if key:
            self.remove(key)

    def _edited(self, item: QTableWidgetItem):
        if self._filling:
            return
        key, c, text = item.data(Qt.UserRole), item.column(), item.text().strip()
        if c == 0:
            if text:
                self.set(key, name=text)
            else:
                self.refresh()
        elif c in (2, 3):
            try:
                value = float(text)
            except ValueError:
                self.win.statusBar().showMessage("Type a number.", 4000)
                self.refresh()
                return
            self.set(key, **{("density" if c == 2 else "shine"): value})
        elif c == 4:
            self.set(key, clear=item.checkState() == Qt.Checked)

    def _double_clicked(self, row: int, column: int):
        if column != 1:
            return
        key = self.table.item(row, 0).data(Qt.UserRole)
        m = self.win.doc.materials[key]
        start = QColor.fromRgbF(*m["color"]) if m["color"] else QColor(140, 150, 180)
        c = QColorDialog.getColor(start, self.dialog, f"Colour of {m['name']}")
        if c.isValid():
            self.set(key, color=[round(c.redF(), 4), round(c.greenF(), 4), round(c.blueF(), 4)])
