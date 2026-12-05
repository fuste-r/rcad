"""The 2D drawing window (📐, Ctrl+D): the model's views on a sheet, with options down the side and
Save as SVG, PDF or DXF. A project keeps its sheets (their settings); the views are made from the
model as it is now, so they are always up to date."""
from __future__ import annotations

import os

from build123d import Compound
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from . import drawing

VIEW_CHOICES = [("front", "Front"), ("top", "Top"), ("right", "Right"), ("left", "Left"), ("iso", "3D view")]


class SheetPreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.sheet: drawing.Sheet | None = None
        self.setMinimumSize(560, 400)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().window())
        if self.sheet is not None:
            drawing.paint(self.sheet, p, self.width(), self.height())
        p.end()


SHEET = {"title": "", "paper": "A3", "scale": None, "views": ["front", "top", "right", "iso"], "hidden": True,
         "dimensions": True, "third_angle": True, "section": None}
SECTION_CHOICES = [(None, "None"), ("front", "Front cut (A–A)"), ("top", "Top cut (B–B)"),
                   ("right", "Right cut (C–C)"), ("left", "Left cut (D–D)")]


def sheet_settings(stored: dict | None, title: str) -> dict:
    """A sheet's settings with anything missing (or not understood) at its default."""
    out = {**SHEET, "title": title}
    for k, v in (stored or {}).items():
        if k in SHEET:
            out[k] = v
    if out["paper"] not in drawing.PAPERS:
        out["paper"] = SHEET["paper"]
    out["views"] = [v for v in out["views"] if v in drawing.VIEWS] if isinstance(out["views"], list) else SHEET["views"]
    if out["section"] not in [k for k, _ in SECTION_CHOICES]:
        out["section"] = None
    return out


class DrawingDialog(QDialog):
    """The sheets kept in the project (doc.drawings): pick one, change it, add or remove sheets.
    Changes go straight into the project (`changed()` is called so it is saved)."""

    def __init__(self, shape, title: str, units: str, parent=None, folder: str = "", sheets: list | None = None,
                 changed=None):
        super().__init__(parent)
        self.setWindowTitle("2D drawing")
        self.shape, self.units, self.folder = shape, units, folder
        self.default_title = title
        self.sheets = sheets if sheets is not None else []  # (the project's own list)
        self.changed = changed or (lambda: None)
        self.stored = bool(self.sheets)  # a first sheet joins the project only once it is changed or saved
        if not self.sheets:
            self.working = [sheet_settings(None, title)]
        else:
            self.working = self.sheets
        self.current = 0
        self._loading = False
        self.preview = SheetPreview(self)
        side = QFormLayout()
        self.sheet_pick = QComboBox()
        add = QPushButton("＋")
        add.setToolTip("A new sheet (kept in the project)")
        add.clicked.connect(self.add_sheet)
        remove = QPushButton("🗑")
        remove.setToolTip("Remove this sheet from the project")
        remove.clicked.connect(self.remove_sheet)
        for b in (add, remove):
            b.setFixedWidth(34)
        row = QHBoxLayout()
        row.addWidget(self.sheet_pick, 1)
        row.addWidget(add)
        row.addWidget(remove)
        self.title_edit = QLineEdit()
        self.paper = QComboBox()
        self.paper.addItems(list(drawing.PAPERS))
        self.scale = QComboBox()
        self.scale.addItem("Fit", None)
        for s in drawing.SCALES:
            self.scale.addItem(drawing.scale_name(s), s)
        self.projection = QComboBox()
        self.projection.addItem("Third angle", True)
        self.projection.addItem("First angle", False)
        self.section = QComboBox()
        for key, label in SECTION_CHOICES:
            self.section.addItem(label, key)
        self.view_boxes = {key: QCheckBox(label) for key, label in VIEW_CHOICES}
        self.hidden = QCheckBox("Hidden lines (dashed)")
        self.dims = QCheckBox("Dimensions and hole sizes")
        side.addRow("Sheet", row)
        side.addRow("Title", self.title_edit)
        side.addRow("Paper", self.paper)
        side.addRow("Scale", self.scale)
        side.addRow("Projection", self.projection)
        views = QVBoxLayout()
        for box in self.view_boxes.values():
            views.addWidget(box)
        side.addRow("Views", views)
        side.addRow("Section", self.section)
        side.addRow(self.hidden)
        side.addRow(self.dims)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        side.addRow(self.status)
        save = QPushButton("💾 Save…")
        save.setToolTip("Save the sheet as SVG, PDF or DXF")
        save.clicked.connect(lambda: self.save())
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(save)
        buttons.addWidget(close)
        left = QVBoxLayout()
        left.addLayout(side)
        left.addStretch(1)
        left.addLayout(buttons)
        holder = QWidget()
        holder.setLayout(left)
        holder.setFixedWidth(270)
        layout = QHBoxLayout(self)
        layout.addWidget(holder)
        layout.addWidget(self.preview, 1)
        for w in (self.paper, self.scale, self.projection, self.section):
            w.currentIndexChanged.connect(self._edited)
        for box in list(self.view_boxes.values()) + [self.hidden, self.dims]:
            box.toggled.connect(self._edited)
        self.title_edit.textChanged.connect(self._edited)
        self.sheet_pick.currentIndexChanged.connect(self.show_sheet)
        self.resize(1250, 780)
        self.sheet = None
        self._fill_pick()
        self.show_sheet(0)

    # -- sheets
    def _fill_pick(self):
        self._loading = True
        self.sheet_pick.clear()
        for k, s in enumerate(self.working):
            self.sheet_pick.addItem(f"{k + 1}: {s.get('title') or 'Untitled'}")
        self.sheet_pick.setCurrentIndex(self.current)
        self._loading = False

    def _store(self):
        """The sheets become the project's (the first change to a new project's sheet)."""
        if not self.stored:
            self.sheets[:] = self.working
            self.working = self.sheets
            self.stored = True

    def add_sheet(self):
        self._store()
        self.working.append(sheet_settings({**self.working[self.current], "title": ""},
                                           f"{self.default_title} ({len(self.working) + 1})"))
        self.current = len(self.working) - 1
        self.changed()
        self._fill_pick()
        self.show_sheet(self.current)

    def remove_sheet(self):
        if len(self.working) <= 1:
            self.status.setText("A project's last sheet can't be removed (close the window instead).")
            return
        self._store()
        del self.working[self.current]
        self.current = min(self.current, len(self.working) - 1)
        self.changed()
        self._fill_pick()
        self.show_sheet(self.current)

    def show_sheet(self, k: int):
        if self._loading or not 0 <= k < len(self.working):
            return
        self.current = k
        s = self.working[k] = sheet_settings(self.working[k], self.default_title)
        self._loading = True
        try:
            self.title_edit.setText(s["title"])
            self.paper.setCurrentText(s["paper"])
            self.scale.setCurrentIndex(max(self.scale.findData(s["scale"]), 0))
            self.projection.setCurrentIndex(0 if s["third_angle"] else 1)
            self.section.setCurrentIndex(max(self.section.findData(s["section"]), 0))
            for key, box in self.view_boxes.items():
                box.setChecked(key in s["views"])
            self.hidden.setChecked(bool(s["hidden"]))
            self.dims.setChecked(bool(s["dimensions"]))
        finally:
            self._loading = False
        self.update_sheet()

    def _edited(self, *_):
        if self._loading:
            return
        self._store()
        s = self.working[self.current]
        s.update(title=self.title_edit.text(), paper=self.paper.currentText(), scale=self.scale.currentData(),
                 third_angle=bool(self.projection.currentData()), section=self.section.currentData(),
                 views=[k for k, b in self.view_boxes.items() if b.isChecked()], hidden=self.hidden.isChecked(),
                 dimensions=self.dims.isChecked())
        self.sheet_pick.setItemText(self.current, f"{self.current + 1}: {s['title'] or 'Untitled'}")
        self.changed()
        self.update_sheet()

    def options(self) -> dict:
        s = self.working[self.current]
        section = s["section"] if s["section"] in s["views"] else None
        return {"names": list(s["views"]), "paper": s["paper"], "scale": s["scale"], "hidden": s["hidden"],
                "dimensions": s["dimensions"], "third_angle": s["third_angle"], "title": s["title"],
                "units": self.units, "section": section}

    def update_sheet(self, *_):
        o = self.options()
        try:
            self.sheet = drawing.make_sheet(self.shape, **o)
        except Exception as e:  # (a projection OpenCascade can't do)
            self.sheet = drawing.make_sheet(None, **{**o, "names": [], "section": None})
            self.status.setText(f"Can't draw the views: {e}")
        else:
            fit = o["scale"] is None
            note = ""
            if self.working[self.current]["section"] and not o["section"]:
                note = " Tick the view the section is of to see it."
            self.status.setText((f"Scale {drawing.scale_name(self.sheet.scale)}{' (fits the paper)' if fit else ''}."
                                 if self.shape is not None else "Nothing to draw yet: make a part first.") + note)
        self.preview.sheet = self.sheet
        self.preview.update()

    def save(self, path: str | None = None) -> bool:
        if path is None:
            name = (self.title_edit.text().strip() or "drawing").replace(os.sep, "_") + ".pdf"
            path, _ = QFileDialog.getSaveFileName(self, "Save drawing", os.path.join(self.folder, name),
                                                  "PDF (*.pdf);;SVG (*.svg);;DXF (*.dxf)")
            if not path:
                return False
            if not os.path.splitext(path)[1]:
                path += ".pdf"
        try:
            drawing.write(self.sheet, path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Save drawing", f"Can't save the drawing: {e}")
            return False
        self.status.setText(f"Saved {os.path.basename(path)}.")
        return True


class DrawingMixin:
    """Mixed into MainWindow."""

    def drawing_shape(self):
        """What a drawing shows: the bodies shown in the view (hidden ones left out)."""
        part = self.doc.part
        if part is None:
            return None
        solids = part.solids()
        hidden = getattr(self.view, "hidden_bodies", set()) or set()
        shown = [s for k, s in enumerate(solids) if k not in hidden] or solids
        return shown[0] if len(shown) == 1 else Compound(shown)

    def open_drawing(self):
        self._settle_session()
        if self.doc.part is None:
            QMessageBox.information(self, "2D drawing", "Make a part first: a drawing shows the model's views.")
            return None
        name = os.path.splitext(os.path.basename(self.path))[0] if self.path else "Untitled"
        units = "in" if getattr(self.unit, "name", "mm") == "in" else "mm"
        dlg = DrawingDialog(self.drawing_shape(), name, units, self, os.path.dirname(self.path or ""),
                            sheets=self.doc.drawings, changed=self.mark_dirty)
        self.drawing_dialog = dlg
        dlg.setWindowModality(Qt.NonModal)
        dlg.show()
        return dlg
