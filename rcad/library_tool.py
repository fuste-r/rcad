"""Create → Standard part…: an ISO screw, nut, washer, dowel pin or ball bearing (see library) put in
as a component. With a hole's round edge selected it goes into that hole (a screw's head or a nut on
the rim, its shank down the hole); otherwise beside the model. Then the component's settings bar
moves and turns it, and changes its size and length (a double-click on its step does too)."""
from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel

from . import imports, library
from .assembly import GAP
from .kernel import Feature


class LibraryTool:
    """The standard parts of one main window (`win.library_tool`)."""

    def __init__(self, win):
        self.win = win
        self.last = library.new_part()  # (the part picked last time)
        self.dialog: QDialog | None = None
        self.kind: QComboBox | None = None
        self.size: QComboBox | None = None
        self.length: QComboBox | None = None
        self.where: QLabel | None = None
        self.threads: QCheckBox | None = None

    # -- the picker
    def open(self) -> QDialog:
        self.win._settle_session()
        if self.dialog is None:
            self._build()
        self.kind.setCurrentIndex(list(library.KINDS).index(self.last["kind"]))
        self._fill_sizes(self.last["size"], self.last["length"])
        self.threads.setChecked(bool(self.last.get("threads")))
        hole = self.hole()
        self.where.setText("It goes into the selected hole." if hole else
                           "Select a hole's round edge first to put it in that hole; otherwise it goes beside "
                           "the model.")
        self.dialog.show()
        self.dialog.raise_()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Standard part")
        form = QFormLayout(d)
        self.kind = QComboBox(d)
        for word in library.KINDS.values():
            self.kind.addItem(word)
        self.kind.currentIndexChanged.connect(lambda _k: self._fill_sizes())
        form.addRow("Part", self.kind)
        self.size = QComboBox(d)
        self.size.currentIndexChanged.connect(lambda _k: self._fill_lengths())
        form.addRow("Size", self.size)
        self.length = QComboBox(d)
        self.length.setEditable(True)
        self.length.setToolTip('A standard length, or type any: mm (20), or inches with a " (3/4")')
        form.addRow("Length", self.length)
        self.threads = QCheckBox("Threads (cut on the shank or in the nut: slower)", d)
        form.addRow(self.threads)
        self.where = QLabel(d)
        self.where.setWordWrap(True)
        form.addRow(self.where)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, d)
        buttons.button(QDialogButtonBox.Ok).setText("Insert")
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(d.reject)
        form.addRow(buttons)
        self.dialog = d

    def _kind(self) -> str:
        return list(library.KINDS)[max(self.kind.currentIndex(), 0)]

    def _fill_sizes(self, size: str | None = None, length: float | None = None):
        kind = self._kind()
        names = library.sizes(kind)
        self.size.blockSignals(True)
        self.size.clear()
        self.size.addItems(names)
        self.size.setCurrentIndex(names.index(size) if size in names else
                                  names.index(library.new_part(kind)["size"]))
        self.size.blockSignals(False)
        self._fill_lengths(length)

    def _fill_lengths(self, length: float | None = None):
        kind, size = self._kind(), self.size.currentText()
        ls = library.lengths(kind, size)
        self.length.clear()
        self.length.addItems([library.length_words(size, x) for x in ls])
        self.length.setEnabled(bool(ls))
        self.threads.setEnabled(kind in library.THREADED)
        if ls:
            want = length if length else library.new_part(kind, size)["length"]
            self.length.setCurrentText(library.length_words(size, want))

    def _ok(self):
        try:
            length = library.parse_length(self.length.currentText()) if self.length.isEnabled() else None
        except (ValueError, ZeroDivisionError):
            self.where.setText('Type the length in mm (20), or in inches with a " (3/4").')
            return
        if length is not None and length <= 0:
            self.where.setText("The length must be more than 0.")
            return
        self.dialog.accept()
        self.insert(self._kind(), self.size.currentText(), length,
                    self.threads.isChecked() and self.threads.isEnabled())

    # -- putting it in
    def hole(self) -> tuple[list, list] | None:
        """(centre, way into the material) of the hole whose round edge is selected, or None."""
        win = self.win
        edges, mesh = win.view.sel_edges, win.doc.mesh
        if len(edges) != 1 or mesh is None or win.doc.part is None:
            return None
        e = next(iter(edges))
        try:
            return library.on_hole(win.doc.part, mesh._edge_shapes[e])
        except (IndexError, AttributeError, ValueError):
            return None

    def insert(self, kind: str, size: str, length: float | None = None, threads: bool = False) -> Feature:
        """Put the part in as a component (into the selected hole if there is one) and open its
        settings bar to move it."""
        p = library.new_part(kind, size, length, threads)
        self.last = dict(p)
        hole = self.hole()
        if hole is not None:
            p["at"], p["dir"] = hole
        f = Feature("component", library.describe(p), imported=library.component_data(p))
        part = self.win.doc.part
        if hole is None and part is not None:  # beside the model, not inside it
            here, it = part.bounding_box(), imports.unpack(f.imported["brep"]).bounding_box()
            f.offset = (round(here.max.X + GAP - it.min.X, 3), 0.0, 0.0)
        self.win.assembly._component_session(f, "Standard part", new=True)
        return f
