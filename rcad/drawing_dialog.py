"""The 2D drawing window (📐, Ctrl+D): the model's views on a sheet, with options down the side and
Save as SVG, PDF or DXF. A project keeps its sheets (their settings); the views are made from the
model as it is now, so they are always up to date."""
from __future__ import annotations

import os

from build123d import Compound
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
                               QWidget)

from . import construction, drawing, mass, threads as threads_mod, windows
from .kernel import exploded_solids

VIEW_CHOICES = [("front", "Front"), ("top", "Top"), ("right", "Right"), ("left", "Left"), ("iso", "3D view")]


class SheetPreview(QWidget):
    clicked = Signal(float, float)  # where on the paper (mm)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sheet: drawing.Sheet | None = None
        self.marks: list = []  # paper points picked so far (a dimension being placed)
        self.setMinimumSize(560, 400)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().window())
        if self.sheet is not None:
            drawing.paint(self.sheet, p, self.width(), self.height())
            p.setPen(QPen(QColor(220, 60, 40), 2))
            for x, y in self.marks:
                px, py = drawing.pixel_point(self.sheet, self.width(), self.height(), x, y)
                p.drawEllipse(QPointF(px, py), 5, 5)
        p.end()

    def mousePressEvent(self, event):
        if self.sheet is not None and event.button() == Qt.LeftButton:
            pos = event.position()
            self.clicked.emit(*drawing.paper_point(self.sheet, self.width(), self.height(), pos.x(), pos.y()))


SHEET = {"title": "", "paper": "A3", "scale": None, "views": ["front", "top", "right", "iso"], "hidden": True,
         "dimensions": True, "third_angle": True, "section": None, "section_at": 0.0, "section_plane": None,
         "details": [], "dims": [], "exploded": False, "parts_list": False, "marks": [], "flat": False,
         "notes": "", "centre_lines": True}
DIM_KINDS = [("auto", "Auto"), ("h", "Across"), ("v", "Up"), ("aligned", "Along"), ("radius", "Radius"),
             ("diameter", "Diameter"), ("angle", "Angle")]
ZOOMS = [2, 3, 4, 5, 10]
SECTION_CHOICES = [(None, "None"), ("front", "Front cut (A–A)"), ("top", "Top cut (B–B)"),
                   ("right", "Right cut (C–C)"), ("left", "Left cut (D–D)"),
                   ("plane", "Along a plane (A–A)")]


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
    try:
        out["section_at"] = float(out["section_at"] or 0.0)
    except (TypeError, ValueError):
        out["section_at"] = 0.0
    if not isinstance(out["section_plane"], int):
        out["section_plane"] = None
    out["exploded"] = out["exploded"] is True
    out["parts_list"] = out["parts_list"] is True
    out["flat"] = out["flat"] is True
    out["centre_lines"] = out["centre_lines"] is not False
    out["notes"] = out["notes"] if isinstance(out["notes"], str) else ""

    def points(d, keys):
        return all(isinstance(d.get(k), (list, tuple)) and len(d[k]) == 3 for k in keys)

    out["details"] = [dict(d) for d in (out["details"] if isinstance(out["details"], list) else [])
                      if isinstance(d, dict) and (d.get("view") in drawing.VIEWS or d.get("view") == "section") and points(d, ("at",))]
    def dim_ok(d) -> bool:
        if not isinstance(d, dict) or not isinstance(d.get("view"), str):
            return False
        kind = d.get("kind", "auto")
        if kind in ("radius", "diameter"):
            return points(d, ("a", "at")) and isinstance(d.get("r"), (int, float))
        if kind == "angle":
            return points(d, ("at",)) and all(isinstance(d.get(k), list) and len(d[k]) == 2 for k in ("la", "lb"))
        return points(d, ("a", "b", "at"))

    out["dims"] = [dict(d) for d in (out["dims"] if isinstance(out["dims"], list) else []) if dim_ok(d)]
    for d in out["dims"]:  # (a tolerance that can't be read is dropped)
        if "tol" in d and not (isinstance(d["tol"], dict) and d["tol"].get("type") in dict(drawing.TOLERANCES)):
            del d["tol"]
    out["marks"] = [dict(m) for m in (out["marks"] if isinstance(out["marks"], list) else [])
                    if isinstance(m, dict) and m.get("kind") in drawing.MARK_KINDS and isinstance(m.get("view"), str)
                    and points(m, ("to", "at"))]
    return out


class DrawingDialog(QDialog):
    """The sheets kept in the project (doc.drawings): pick one, change it, add or remove sheets.
    Changes go straight into the project (`changed()` is called so it is saved)."""

    def __init__(self, shape, title: str, units: str, parent=None, folder: str = "", sheets: list | None = None,
                 changed=None, planes: dict | None = None, exploded=None, bodies: dict | None = None,
                 flat=None, threads: list | None = None):
        super().__init__(parent)
        self.setWindowTitle("2D drawing")
        self.units, self.folder = units, folder
        self.shapes = {False: shape, True: exploded}  # the model as it is, and exploded (None: it isn't)
        # the bodies drawn, as it is and exploded: [{"name", "material", "mass", "solid"}] (for parts lists)
        self.bodies = bodies or {False: [], True: []}
        self._parts = {}  # parts_list(...) for each, made when a sheet first asks for it
        self.flat = flat  # the sheet metal part's flat pattern (sheet_metal.flat_pattern), or None
        self.threads = threads or []  # the model's threads, for hole callouts (see drawing.make_sheet)
        self.default_title = title
        self.sheets = sheets if sheets is not None else []  # (the project's own list)
        self.changed = changed or (lambda: None)
        self.planes = planes or {}  # construction plane step -> (name, point, normal)
        self.picking = None  # "dim" or "detail" while clicks on the preview place one
        self.picks: list = []  # (view name, view point) picked so far
        self.stored = bool(self.sheets)  # a first sheet joins the project only once it is changed or saved
        if not self.sheets:
            self.working = [sheet_settings(None, title)]
        else:
            self.working = self.sheets
        self.current = 0
        self._loading = False
        self.preview = SheetPreview(self)
        self.sheet_pick = QComboBox()
        add = QPushButton("＋")
        add.setToolTip("A new sheet (kept in the project)")
        add.clicked.connect(self.add_sheet)
        remove = QPushButton("🗑")
        remove.setToolTip("Remove this sheet from the project")
        remove.clicked.connect(self.remove_sheet)
        for b in (add, remove):
            b.setFixedWidth(36)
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
        self.through = QComboBox()
        self.through.setToolTip("Where the section cuts: through the part's middle, or a construction plane "
                                "square to the way the view looks")
        self.section_at = QDoubleSpinBox()
        self.section_at.setRange(-1e5, 1e5)
        self.section_at.setDecimals(2)
        self.section_at.setSuffix(" mm")
        self.section_at.setToolTip("How far from there to cut (+ toward you)")
        self.add_dim = QPushButton("📏 Dimension")
        self.add_dim.setToolTip("Click what to measure on a view (two corners, a circle, or two edges), then "
                                "where the dimension goes")
        self.add_dim.clicked.connect(lambda: self.start_picking("dim"))
        self.dim_kind = QComboBox()
        for key, label in DIM_KINDS:
            self.dim_kind.addItem(label, key)
        self.dim_kind.setToolTip("Between two corners: across, up, along the line between them, or whichever "
                                 "of across and up is longer (Auto); or a circle's radius or diameter, or the "
                                 "angle between two edges")
        self.add_detail = QPushButton("🔍 Detail")
        self.add_detail.setToolTip("Click the middle of what to enlarge on a view, then how far round it")
        self.add_detail.clicked.connect(lambda: self.start_picking("detail"))
        self.zoom = QComboBox()
        for z in ZOOMS:
            self.zoom.addItem(f"{z}:1", z)
        self.zoom.setToolTip("How much a detail is enlarged (the picked one, and new ones)")
        self.zoom.currentIndexChanged.connect(self._zoom_changed)
        self.add_mark = QPushButton("✒ Symbol")
        self.add_mark.setToolTip("Click the edge or point it marks on a view, then where the symbol goes")
        self.add_mark.clicked.connect(lambda: self.start_picking("mark"))
        self.mark_kind = QComboBox()
        self.mark_kind.addItem("Surface finish", ("finish", None))
        self.mark_kind.addItem("Datum", ("datum", None))
        for key, (name, sign) in drawing.GDT.items():
            self.mark_kind.addItem(f"{sign} {name}", ("fcf", key))
        self.mark_kind.setToolTip("A surface finish sign, a datum letter, or a geometric tolerance frame")
        self.mark_kind.currentIndexChanged.connect(self._mark_kind_changed)
        self.mark_text = QLineEdit("Ra 1.6")
        self.mark_text.setToolTip("Surface finish: its value (Ra 1.6). Datum: its letter. Geometric tolerance: "
                                  "the tolerance, then any datums (0.05 A B)")
        self.tol_kind = QComboBox()
        for key, label in drawing.TOLERANCES:
            self.tol_kind.addItem(label, key)
        self.tol_kind.setToolTip("The picked dimension's tolerance")
        self.tol_text = QLineEdit()
        self.tol_text.setPlaceholderText("0.1")
        self.tol_text.setToolTip("± equal: 0.1. Deviations or limits: the upper then the lower (+0.1 -0.05). "
                                 "Fit: H7 (or H7/g6)")
        self.tol_kind.currentIndexChanged.connect(self._tolerance_edited)
        self.tol_text.editingFinished.connect(self._tolerance_edited)
        self.added = QListWidget()
        self.added.setMaximumHeight(90)
        self.added.currentRowChanged.connect(self._added_picked)
        drop = QPushButton("🗑")
        drop.setFixedWidth(36)
        drop.setToolTip("Remove the picked dimension or detail")
        drop.clicked.connect(self.remove_added)
        self.preview.clicked.connect(self.on_paper_click)
        self.view_boxes = {key: QCheckBox(label) for key, label in VIEW_CHOICES}
        self.hidden = QCheckBox("Hidden lines (dashed)")
        self.dims = QCheckBox("Dimensions and hole sizes")
        self.exploded = QCheckBox("Exploded (as Explode left it)")
        self.exploded.setToolTip("Draw the bodies spread apart the way the model's exploded view has them")
        self.flat_box = QCheckBox("Flat pattern (sheet metal)")
        self.flat_box.setToolTip("The sheet metal part unfolded, beside the views: its outline, the bend lines "
                                 "dashed with each bend's way and angle, and its overall size")
        self.flat_box.setEnabled(flat is not None)
        self.parts_box = QCheckBox("Parts list and balloons")
        self.parts_box.setToolTip("A table of the parts (item, name, quantity, material, mass) above the title "
                                  "block, and a numbered balloon on the 3D view for each")
        self.centre_box = QCheckBox("Centre lines")
        self.centre_box.setToolTip("Chain lines across each round hole seen end on, and along each seen from the side")
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Notes, a line each (numbered on the sheet): Break sharp edges…")
        self.notes.setFixedHeight(64)
        self.notes.setToolTip("General notes, at the bottom left of the sheet: material, finish, what isn't drawn")
        holder = self._side(row, drop)
        layout = QHBoxLayout(self)
        layout.addWidget(holder)
        layout.addWidget(self.preview, 1)
        windows.dress(self, self.save_button)
        for w in (self.paper, self.scale, self.projection, self.section, self.through):
            w.currentIndexChanged.connect(self._edited)
        self.section_at.valueChanged.connect(self._edited)
        for box in list(self.view_boxes.values()) + [self.hidden, self.dims, self.exploded, self.parts_box, self.flat_box,
                                                     self.centre_box]:
            box.toggled.connect(self._edited)
        self.notes.textChanged.connect(self._edited)
        self.title_edit.textChanged.connect(self._edited)
        self.sheet_pick.currentIndexChanged.connect(self.show_sheet)
        self.resize(1250, 780)
        self.sheet = None
        self._fill_pick()
        self.show_sheet(0)

    def _side(self, sheets: QHBoxLayout, drop: QPushButton) -> QWidget:
        """The settings beside the sheet, under headings; they scroll when the window is low, Save doesn't."""
        side = QFormLayout()
        side.setContentsMargins(0, 0, 10, 0)
        side.setHorizontalSpacing(10)
        side.setVerticalSpacing(7)
        side.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        for pick in (self.sheet_pick, self.paper, self.scale, self.projection, self.section, self.through, self.dim_kind,
                     self.mark_kind, self.zoom, self.tol_kind):  # (as wide as there is room, not as their longest choice)
            pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            pick.setMinimumContentsLength(4)
            pick.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.section_at.setFixedWidth(96)

        def beside(*widgets) -> QHBoxLayout:
            row = QHBoxLayout()
            row.setSpacing(7)
            for w, stretch in widgets:
                row.addWidget(w, stretch)
            return row
        sheets.setSpacing(7)
        side.addRow(sheets)
        side.addRow("Title", self.title_edit)
        side.addRow("Paper", self.paper)
        side.addRow("Scale", self.scale)
        side.addRow("Projection", self.projection)
        side.addRow(windows.heading("Views"))
        views = QGridLayout()
        views.setVerticalSpacing(7)
        for k, box in enumerate(self.view_boxes.values()):
            views.addWidget(box, k // 3, k % 3)
        side.addRow(views)
        side.addRow("Section", self.section)
        side.addRow("Through", beside((self.through, 1), (self.section_at, 0)))
        side.addRow(windows.heading("Show"))
        for box in (self.hidden, self.dims, self.centre_box, self.parts_box, self.exploded, self.flat_box):
            side.addRow(box)
        side.addRow(windows.heading("Add to the sheet"))
        for b in (self.add_dim, self.add_mark, self.add_detail):
            b.setMinimumWidth(118)
        side.addRow(beside((self.add_dim, 0), (self.dim_kind, 1)))
        side.addRow(beside((self.add_mark, 0), (self.mark_kind, 1)))
        side.addRow("Symbol text", self.mark_text)
        side.addRow(beside((self.add_detail, 0), (self.zoom, 1)))
        side.addRow(windows.heading("Added"))
        added = beside((self.added, 1))
        added.addWidget(drop, 0, Qt.AlignTop)
        side.addRow(added)
        side.addRow("Tolerance", beside((self.tol_kind, 1), (self.tol_text, 1)))
        side.addRow(windows.heading("Notes"))
        side.addRow(self.notes)
        inside = QWidget()
        inside.setLayout(side)
        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.side_scroll.setWidget(inside)
        self.status = windows.quiet(QLabel(""))
        self.save_button = QPushButton("💾 Save…")
        self.save_button.setToolTip("Save the sheet as SVG, PDF or DXF")
        self.save_button.clicked.connect(lambda: self.save())
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.side_scroll, 1)
        left.addWidget(self.status)
        left.addLayout(beside((self.save_button, 1), (close, 1)))
        holder = QWidget()
        holder.setLayout(left)
        holder.setFixedWidth(330)
        return holder

    @property
    def shape(self):
        """What the current sheet draws: the model, or the model exploded when the sheet asks for that
        (and the model is exploded)."""
        s = self.working[self.current] if self.working else {}
        return self.shapes[True] if s.get("exploded") and self.shapes[True] is not None else self.shapes[False]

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
            self._fill_through(s)
            self.section_at.setValue(s["section_at"])
            self._fill_added(s)
            for key, box in self.view_boxes.items():
                box.setChecked(key in s["views"])
            self.hidden.setChecked(bool(s["hidden"]))
            self.dims.setChecked(bool(s["dimensions"]))
            self.exploded.setChecked(s["exploded"])
            self.parts_box.setChecked(s["parts_list"])
            self.flat_box.setChecked(s["flat"])
            self.centre_box.setChecked(s["centre_lines"])
            if self.notes.toPlainText() != s["notes"]:
                self.notes.setPlainText(s["notes"])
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
                 dimensions=self.dims.isChecked(), exploded=self.exploded.isChecked(),
                 parts_list=self.parts_box.isChecked(), flat=self.flat_box.isChecked(),
                 centre_lines=self.centre_box.isChecked(), notes=self.notes.toPlainText(),
                 section_at=self.section_at.value(),
                 section_plane=self.through.currentData())
        self._loading = True
        try:
            self._fill_through(s)  # (the planes square to the section's view)
            s["section_plane"] = self.through.currentData()
        finally:
            self._loading = False
        self.sheet_pick.setItemText(self.current, f"{self.current + 1}: {s['title'] or 'Untitled'}")
        self.changed()
        self.update_sheet()

    def options(self) -> dict:
        s = self.working[self.current]
        section = s["section"] if s["section"] in s["views"] or s["section"] == "plane" else None
        at = s["section_at"]
        along = None
        if section == "plane":  # a construction plane at any angle, moved `at` along its normal
            if s["section_plane"] in self.planes:
                _name, point, normal = self.planes[s["section_plane"]]
                n = np.asarray(normal, float) / np.linalg.norm(normal)
                along = (np.asarray(point, float) + n * at, n)
            else:
                section = None
        elif section and s["section_plane"] is not None and s["section_plane"] in self.planes and self.shape is not None:
            _name, point, normal = self.planes[s["section_plane"]]
            base = drawing.section_offset(self.shape, section, point, normal)
            at += base if base is not None else 0.0
        return {"names": list(s["views"]), "paper": s["paper"], "scale": s["scale"], "hidden": s["hidden"],
                "dimensions": s["dimensions"], "third_angle": s["third_angle"], "title": s["title"],
                "units": self.units, "section": section, "section_at": at, "details": list(s["details"]),
                "dims": list(s["dims"]), "section_along": along, "parts": self.parts() if s["parts_list"] else None,
                "marks": list(s["marks"]), "flat": self.flat if s["flat"] else None,
                "threads": self.threads if self.shape is not self.shapes[True] else [], "notes": s["notes"],
                "centre_lines": s["centre_lines"]}

    def parts(self) -> list[dict] | None:
        """The parts list of what the current sheet draws (None when it draws nothing)."""
        if self.shape is None:
            return None
        key = self.shape is self.shapes[True]
        if key not in self._parts:
            self._parts[key] = drawing.parts_list(self.bodies.get(key) or [])
        return self._parts[key] or None

    # -- section planes
    def _fill_through(self, s: dict):
        """The middle, and the construction planes square to the section's view."""
        self.through.clear()
        if s["section"] == "plane":  # any construction plane
            for j, (name, _point, _normal) in sorted(self.planes.items()):
                self.through.addItem(name, j)
            if not self.planes:
                self.through.addItem("(make a construction plane)", None)
        else:
            self.through.addItem("The middle", None)
        if s["section"] and s["section"] != "plane" and self.shape is not None:
            for j, (name, point, normal) in sorted(self.planes.items()):
                if drawing.section_offset(self.shape, s["section"], point, normal) is not None:
                    self.through.addItem(name, j)
        k = self.through.findData(s["section_plane"])
        self.through.setCurrentIndex(max(k, 0))
        self.through.setEnabled(bool(s["section"]))
        self.section_at.setEnabled(bool(s["section"]))

    # -- dimensions and details placed by hand
    def _fill_added(self, s: dict):
        self.added.clear()
        for k, d in enumerate(s["details"]):
            letter = drawing.DETAIL_LETTERS[k] if k < len(drawing.DETAIL_LETTERS) else "?"
            where = "section" if d["view"] == "section" else drawing.NAMES.get(d["view"], d["view"])
            self.added.addItem(f"Detail {letter} ({where}, {d.get('zoom', 2):g}:1)")
        for k, d in enumerate(s["dims"]):
            kind = dict(DIM_KINDS).get(d.get("kind", "auto"), "Auto")
            where = (d["view"].replace("detail:", "detail ") if d["view"].startswith("detail:")
                     else "section" if d["view"] == "section" else drawing.NAMES.get(d["view"], d["view"]))
            tol = drawing.tolerance_text("", 0.0, d.get("tol"), self.units).strip() if d.get("tol") else ""
            self.added.addItem(f"Dimension {k + 1} ({where}, {kind.lower()})" + (f" {tol}" if tol else ""))
        for d in s["marks"]:
            what = (drawing.GDT.get(d.get("char"), ("Geometric tolerance", ""))[0] if d["kind"] == "fcf"
                    else drawing.MARK_KINDS[d["kind"]])
            self.added.addItem(f"{what}: {d.get('text', '')}")

    PROMPTS = {"dim": ["Click the first corner on a view.", "Click the second corner.",
                       "Click where the dimension line goes."],
               "radius": ["Click a circle or arc on a view.", "Click where the size goes."],
               "angle": ["Click a straight edge on a view.", "Click the other edge.",
                         "Click where the arc goes (in the corner to measure)."],
               "mark": ["Click the edge or point the symbol marks on a view.", "Click where the symbol goes."],
               "detail": ["Click the middle of what to enlarge on a view.", "Click how far round it to take in."]}

    def start_picking(self, what: str):
        if what == "dim":  # (the kind picked beside the button says what to click)
            kind = self.dim_kind.currentData()
            what = "radius" if kind in ("radius", "diameter") else "angle" if kind == "angle" else "dim"
        self.picking, self.picks = what, []
        self.preview.marks = []
        self.preview.update()
        self.status.setText(self.PROMPTS[what][0])

    def on_paper_click(self, x: float, y: float):
        what = self.picking
        if what is None or self.sheet is None:
            return
        if self.picks:
            v = next((v for v in self.sheet.views if v.name == self.picks[0][0]), None)
        else:
            v = drawing.view_at(self.sheet, x, y)
        if v is None:
            self.status.setText("Click on a view (not the 3D one).")
            return
        p = v.from_paper([(x, y)], self.sheet.scale)[0]
        reach = 3.0 / (self.sheet.scale * v.zoom)  # 3 mm on the paper
        n = len(self.picks)
        extra = None
        if what == "dim" and n < 2:  # a corner of the model (followed as it changes), else of the view
            found = drawing.pick_corner(self.shape, v, p, reach) if self.shape is not None else None
            if found is not None:
                extra, p = found[0], v.to_view(found[1])
            else:
                near = drawing.snap(self.sheet, v, x, y)
                if near is None:
                    self.status.setText("Click on a corner (the end of a line or the middle of a circle).")
                    return
                p = near
        elif what == "mark" and n == 0:  # (onto a corner when one is near, else just where it was clicked)
            near = drawing.snap(self.sheet, v, x, y, reach=1.5)
            if near is not None:
                p = near
        elif what in ("radius", "angle") and (n < 1 or (what == "angle" and n < 2)):
            kind = "circle" if what == "radius" else "line"
            found = drawing.pick_edge(self.shape, v, p, reach, kind) if self.shape is not None else None
            if found is None:
                self.status.setText("Click on a circle or arc seen face on." if kind == "circle"
                                    else "Click on a straight edge.")
                return
            extra = found
        self.picks.append((v.name, p, extra))
        self.preview.marks.append(tuple(v.paper([p], self.sheet.scale)[0]))
        self.preview.update()
        if len(self.picks) < len(self.PROMPTS[what]):
            self.status.setText(self.PROMPTS[what][len(self.picks)])
            return
        model = lambda q: [round(float(c), 6) for c in v.to_model(q)]
        kind = self.dim_kind.currentData()
        if what == "dim":
            (_n, a, ra), (_n2, b, rb), (_n3, at, _x) = self.picks
            item = {"view": v.name, "a": model(a), "b": model(b), "at": model(at), "kind": kind}
            for key, ref, q in (("ra", ra, a), ("rb", rb, b)):
                if ref is not None:
                    item[key] = ref
            for key, ref in (("a", ra), ("b", rb)):  # the model point itself, not its shadow on the middle
                if ref is not None and "vertex" in ref:
                    item[key] = [round(float(c), 6) for c in ref["vertex"]["at"]]
            self.add(v, item, "dims")
        elif what == "radius":
            (_n, _p, (sig, edge)), (_n2, at, _x) = self.picks
            from . import refs
            centre, _axis, r = refs._circle(edge)
            self.add(v, {"view": v.name, "kind": kind, "edge": sig, "a": [round(float(c), 6) for c in centre],
                         "r": round(float(r), 6), "at": model(at)}, "dims")
        elif what == "angle":
            (_n, _p, (sa, ea)), (_n2, _p2, (sb, eb)), (_n3, at, _x) = self.picks
            line = lambda e: [[round(float(c), 6) for c in tuple(e @ t)] for t in (0, 1)]
            item = {"view": v.name, "kind": "angle", "ea": sa, "eb": sb, "la": line(ea), "lb": line(eb),
                    "at": model(at)}
            corner = drawing.line_crossing(v, ea, eb)
            if corner is not None:
                item["x"] = model(corner)
            self.add(v, item, "dims")
        elif what == "mark":
            (_n, to, _e), (_n2, at, _x) = self.picks
            kind, char = self.mark_kind.currentData()
            text = self.mark_text.text().strip() or {"finish": "Ra 1.6", "datum": "A"}.get(kind, "0.1")
            item = {"view": v.name, "kind": kind, "to": model(to), "at": model(at), "text": text}
            if char:
                item["char"] = char
            self.add(v, item, "marks")
        else:
            (_n, c, _e), (_n2, rim, _x) = self.picks
            r = float(np.linalg.norm(rim - c))
            if r < 1e-6:
                return
            self.add(v, {"view": v.name, "at": model(c), "r": round(r, 3), "zoom": self.zoom.currentData()},
                     "details")

    def add(self, v, item: dict, key: str):
        """Keep a placed dimension or detail on the sheet (its points as model points)."""
        if key == "details" and v.parent:
            self.status.setText("A detail is taken from a view, not from another detail.")
            self.picking, self.picks, self.preview.marks = None, [], []
            return
        self._store()
        s = self.working[self.current]
        s[key].append(item)
        self.picking, self.picks, self.preview.marks = None, [], []
        self.changed()
        self._fill_added(s)
        self.update_sheet()

    def _added_item(self, row: int):
        s = self.working[self.current]
        if 0 <= row < len(s["details"]):
            return "details", row
        if 0 <= row - len(s["details"]) < len(s["dims"]):
            return "dims", row - len(s["details"])
        if 0 <= row - len(s["details"]) - len(s["dims"]) < len(s["marks"]):
            return "marks", row - len(s["details"]) - len(s["dims"])
        return None

    def _added_picked(self, row: int):
        found = self._added_item(row)
        dim = (self.working[self.current]["dims"][found[1]] if found and found[0] == "dims" else None)
        takes = dim is not None and dim.get("kind") != "angle"
        self.tol_kind.blockSignals(True)
        kind, words = drawing.tolerance_words(dim.get("tol") if takes else None)
        self.tol_kind.setCurrentIndex(max(self.tol_kind.findData(kind), 0))
        self.tol_kind.blockSignals(False)
        self.tol_text.setText(words)
        for w in (self.tol_kind, self.tol_text):
            w.setEnabled(takes)
        if found and found[0] == "details":
            z = self.working[self.current]["details"][found[1]].get("zoom", 2)
            self.zoom.blockSignals(True)
            self.zoom.setCurrentIndex(max(self.zoom.findData(z), 0))
            self.zoom.blockSignals(False)

    def _mark_kind_changed(self, *_):
        kind, _char = self.mark_kind.currentData()
        examples = {"finish": "Ra 1.6", "datum": "A", "fcf": "0.05 A"}
        if self.mark_text.text().strip() in examples.values() or not self.mark_text.text().strip():
            self.mark_text.setText(examples[kind])

    def _tolerance_edited(self, *_):
        """The picked dimension takes the tolerance typed beside Tolerance (None takes it away)."""
        found = self._added_item(self.added.currentRow())
        if self._loading or not found or found[0] != "dims":
            return
        dim = self.working[self.current]["dims"][found[1]]
        kind, words = self.tol_kind.currentData(), self.tol_text.text()
        tol = drawing.parse_tolerance(kind, words)
        if kind and words.strip() and tol is None:
            self.status.setText("Type the tolerance as 0.1 (±), +0.1 -0.05 (deviations or limits) or H7 (a fit).")
            return
        if tol == dim.get("tol") or (tol is None and "tol" not in dim):
            return
        self._store()
        dim = self.working[self.current]["dims"][found[1]]
        if tol is None:
            dim.pop("tol", None)
        else:
            dim["tol"] = tol
        row = self.added.currentRow()
        self.changed()
        self._fill_added(self.working[self.current])
        self.added.setCurrentRow(row)
        self.update_sheet()

    def _zoom_changed(self, *_):
        found = self._added_item(self.added.currentRow())
        if self._loading or not found or found[0] != "details":
            return
        self._store()
        row = self.added.currentRow()
        self.working[self.current]["details"][found[1]]["zoom"] = self.zoom.currentData()
        self.changed()
        self._fill_added(self.working[self.current])
        self.added.setCurrentRow(row)
        self.update_sheet()

    def remove_added(self):
        found = self._added_item(self.added.currentRow())
        if not found:
            self.status.setText("Pick a dimension, symbol or detail in the list to remove it.")
            return
        self._store()
        del self.working[self.current][found[0]][found[1]]
        self.changed()
        self._fill_added(self.working[self.current])
        self.update_sheet()

    def update_sheet(self, *_):
        o = self.options()
        try:
            self.sheet = drawing.make_sheet(self.shape, **o)
        except Exception as e:  # (a projection OpenCascade can't do, a section plane that misses)
            self.sheet = drawing.make_sheet(None, **{**o, "names": [], "section": None, "details": [], "dims": [], "marks": [],
                                                     "section_along": None, "parts": None})
            self.status.setText(f"Can't draw the views: {e}")
        else:
            fit = o["scale"] is None
            note = ""
            if self.working[self.current]["exploded"] and self.shapes[True] is None:
                note = " The model isn't exploded (💥 Explode), so it is drawn together."
            elif self.working[self.current]["section"] == "plane" and not o["section"]:
                note = " Pick the construction plane to cut along (Through)."
            elif self.working[self.current]["section"] and not o["section"]:
                note = " Tick the view the section is of to see it."
            off = sum(v.dims_off for v in self.sheet.views)
            if off:
                note += (f" {off} dimension{'s' if off > 1 else ''} no longer end{'' if off > 1 else 's'} on corners "
                         "(marked ?): the model changed.")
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

    def drawing_bodies(self, exploded: bool = False) -> list[tuple[int, object]] | None:
        """(body, solid) of the bodies a drawing shows: those shown in the view (hidden ones left out),
        spread apart as the exploded view has them when asked for (None when the model isn't exploded)."""
        part = self.doc.part
        if part is None:
            return None
        if exploded and not (self.doc.exploded and len(part.solids()) > 1):
            return None
        solids = exploded_solids(part, self.doc.exploded, self.doc.explode_along) if exploded else part.solids()
        hidden = getattr(self.view, "hidden_bodies", set()) or set()
        return [(k, s) for k, s in enumerate(solids) if k not in hidden] or list(enumerate(solids))

    def drawing_shape(self, exploded: bool = False):
        """What a drawing shows (see drawing_bodies), as one shape."""
        shown = self.drawing_bodies(exploded)
        if shown is None:
            return None
        return shown[0][1] if len(shown) == 1 else Compound([s for _k, s in shown])

    def drawing_parts(self, exploded: bool = False) -> list[dict]:
        """The bodies a drawing shows, for its parts list: {"name", "material", "mass", "solid"}."""
        shown = self.drawing_bodies(exploded) or []
        looks = self.doc.body_looks()
        unit = self.unit
        out = []
        for k, s in shown:
            look = looks.get(k, {})
            grams = float(s.volume) * mass.density(look, self.doc.materials) / 1000
            out.append({"name": look.get("name") or f"Body {k + 1}",
                        "material": mass.material_name(look, self.doc.materials),
                        "mass": mass.fmt_mass(grams, unit), "solid": s})
        return out

    def drawing_threads(self) -> list[dict]:
        """The model's threads, for the drawing's hole callouts (see drawing.make_sheet)."""
        out = []
        for i, f in enumerate(self.doc.features[:self.doc.applied]):
            t = f.thread
            if f.kind != "thread" or not f.visible or i in self.doc.errors or not t or not t.get("axis"):
                continue
            p, u = t["axis"]
            out.append({"p": np.asarray(p, float), "u": np.asarray(u, float), "r": float(t.get("r", 0.0)),
                        "words": threads_mod.size_words(t["size"]).replace(" fine", "") if t["size"] in threads_mod.SIZES else t["size"],
                        "length": float(f.value), "external": bool(t.get("external"))})
        return out

    def drawing_flat(self):
        """The flat pattern of the model's (last) sheet metal part, or None."""
        steps = [i for i, f in enumerate(self.doc.features[:self.doc.applied])
                 if f.kind == "sheet" and i not in self.doc.errors]
        if not steps:
            return None
        try:
            return self.doc.flat_pattern(steps[-1])
        except ValueError:
            return None

    def open_drawing(self):
        self._settle_session()
        if self.doc.part is None:
            QMessageBox.information(self, "2D drawing", "Make a part first: a drawing shows the model's views.")
            return None
        getattr(self, "tutorial_note", lambda _n: None)("drawing")
        name = os.path.splitext(os.path.basename(self.path))[0] if self.path else "Untitled"
        units = "in" if getattr(self.unit, "name", "mm") == "in" else "mm"
        planes = {}
        for j, g in enumerate(self.doc.features[:self.doc.applied]):
            if g.kind == "plane":
                try:
                    o, _x, n = construction.plane_frame(self.doc._datum_at(j, "plane", "its plane"))
                except ValueError:
                    continue
                planes[j] = (g.name or f"Plane #{j}", o, n)
        dlg = DrawingDialog(self.drawing_shape(), name, units, self, os.path.dirname(self.path or ""),
                            sheets=self.doc.drawings, changed=self.mark_dirty, planes=planes,
                            exploded=self.drawing_shape(exploded=True),
                            bodies={False: self.drawing_parts(), True: self.drawing_parts(exploded=True)},
                            flat=self.drawing_flat(), threads=self.drawing_threads())
        self.drawing_dialog = dlg
        dlg.setWindowModality(Qt.NonModal)
        dlg.show()
        return dlg
