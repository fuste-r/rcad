"""The 2D drawing window (📐, Ctrl+D): the model's views on a sheet, with options down the side and
Save as SVG, PDF or DXF. It is made from the model as it is now, so it is always up to date."""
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


class DrawingDialog(QDialog):
    def __init__(self, shape, title: str, units: str, parent=None, folder: str = ""):
        super().__init__(parent)
        self.setWindowTitle("2D drawing")
        self.shape, self.units, self.folder = shape, units, folder
        self.preview = SheetPreview(self)
        side = QFormLayout()
        self.title_edit = QLineEdit(title)
        self.paper = QComboBox()
        self.paper.addItems(list(drawing.PAPERS))
        self.paper.setCurrentText("A3")
        self.scale = QComboBox()
        self.scale.addItem("Fit", None)
        for s in drawing.SCALES:
            self.scale.addItem(drawing.scale_name(s), s)
        self.projection = QComboBox()
        self.projection.addItem("Third angle", True)
        self.projection.addItem("First angle", False)
        self.view_boxes = {}
        for key, label in VIEW_CHOICES:
            box = QCheckBox(label)
            box.setChecked(key in ("front", "top", "right", "iso"))
            self.view_boxes[key] = box
        self.hidden = QCheckBox("Hidden lines (dashed)")
        self.hidden.setChecked(True)
        self.dims = QCheckBox("Dimensions and hole sizes")
        self.dims.setChecked(True)
        side.addRow("Title", self.title_edit)
        side.addRow("Paper", self.paper)
        side.addRow("Scale", self.scale)
        side.addRow("Projection", self.projection)
        views = QVBoxLayout()
        for box in self.view_boxes.values():
            views.addWidget(box)
        side.addRow("Views", views)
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
        holder.setFixedWidth(240)
        layout = QHBoxLayout(self)
        layout.addWidget(holder)
        layout.addWidget(self.preview, 1)
        for w in (self.paper, self.scale, self.projection):
            w.currentIndexChanged.connect(self.update_sheet)
        for box in list(self.view_boxes.values()) + [self.hidden, self.dims]:
            box.toggled.connect(self.update_sheet)
        self.title_edit.textChanged.connect(self.update_sheet)
        self.resize(1200, 760)
        self.sheet = None
        self.update_sheet()

    def options(self) -> dict:
        return {"names": [k for k, b in self.view_boxes.items() if b.isChecked()], "paper": self.paper.currentText(),
                "scale": self.scale.currentData(), "hidden": self.hidden.isChecked(),
                "dimensions": self.dims.isChecked(), "third_angle": self.projection.currentData(),
                "title": self.title_edit.text(), "units": self.units}

    def update_sheet(self, *_):
        o = self.options()
        try:
            self.sheet = drawing.make_sheet(self.shape, **o)
        except Exception as e:  # (a projection OpenCascade can't do)
            self.sheet = drawing.make_sheet(None, **{**o, "names": []})
            self.status.setText(f"Can't draw the views: {e}")
        else:
            fit = o["scale"] is None
            self.status.setText(f"Scale {drawing.scale_name(self.sheet.scale)}{' (fits the paper)' if fit else ''}."
                                if self.shape is not None else "Nothing to draw yet: make a part first.")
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
        dlg = DrawingDialog(self.drawing_shape(), name, units, self, os.path.dirname(self.path or ""))
        self.drawing_dialog = dlg
        dlg.setWindowModality(Qt.NonModal)
        dlg.show()
        return dlg
