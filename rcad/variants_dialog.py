"""Variants of a part: named sets of the variables' values (M6 / M8 / M10, say) kept with the project.
The Variant list on the Variables bar switches between them (one undo step, and the model rebuilds);
Variants… opens a table of them, a row a variant and a column a variable, to add (from the values
now), rename, change, remove, use, and export each variant as its own STEP, STL or 3MF file."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import windows
from .expression_eval import _evaluate_expression

NONE = "No variant"
FILTER = "STEP (*.step *.stp);;STL (*.stl);;3MF, bodies in their colours (*.3mf)"


class VariantsTool:
    """The variants of one main window's project (`win.variants_tool`)."""

    def __init__(self, win):
        self.win = win
        self.pick: QComboBox | None = None
        self.dialog: QDialog | None = None
        self.table: QTableWidget | None = None
        self.note: QLabel | None = None
        self._filling = False

    # -- the Variant list on the Variables bar
    def make_pick(self) -> QComboBox:
        self.pick = QComboBox()
        self.pick.setToolTip("Switch the variables to one of the part's variants (Variants… makes them)")
        self.pick.setMinimumContentsLength(8)
        self.pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pick.activated.connect(self._picked)
        self.refresh()
        return self.pick

    def _picked(self, k: int):
        name = self.pick.itemData(k)
        if name and name != self.win.doc.variant:
            if not self.win.use_variant(name):
                self.refresh()

    def refresh(self):
        """Show the project's variants (after a change, an undo, opening a project)."""
        doc = self.win.doc
        if self.pick is not None:
            self.pick.blockSignals(True)
            self.pick.clear()
            self.pick.addItem(NONE if not doc.variant else "—", "")
            for name in doc.variants:
                self.pick.addItem(name, name)
            self.pick.setCurrentIndex(max(self.pick.findData(doc.variant), 0))
            self.pick.setEnabled(bool(doc.variants))
            if self.pick.parentWidget() is not None or not doc.variants:
                self.pick.setVisible(bool(doc.variants))  # (nothing to pick from: out of the way)
            self.pick.blockSignals(False)
        if self.dialog is not None and self.dialog.isVisible():
            self._fill()

    # -- the Variants window
    def show(self):
        self.win._settle_session()
        if self.dialog is None:
            self._build()
        self._fill()
        self.dialog.show()
        self.dialog.raise_()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Variants")
        d.setWindowModality(Qt.NonModal)
        lay = QVBoxLayout(d)
        self.note = QLabel(d)
        windows.quiet(self.note)
        lay.addWidget(self.note)
        self.table = QTableWidget(0, 1, d)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._edited)
        self.table.setToolTip("A row a variant, a column a variable (mm, or degrees for angles). Type in a cell "
                              "to change it; the name renames the variant.")
        lay.addWidget(self.table)
        row = QHBoxLayout()
        for text, tip, slot in [("＋ Add", "A new variant with the variables' values now", self.add),
                                ("✓ Use", "Set the variables to the picked variant", self._use_picked),
                                ("🗑 Remove", "Remove the picked variant", self._remove_picked),
                                ("📤 Export each…", "Each variant as its own STEP, STL or 3MF file", self.export_each)]:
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
        d.resize(640, 340)
        self.dialog = d

    def names(self) -> list[str]:
        return list(self.win.doc.variables)

    def _fill(self):
        doc = self.win.doc
        names = self.names()
        self._filling = True
        try:
            self.table.setColumnCount(1 + len(names))
            self.table.setHorizontalHeaderLabels(["Variant"] + names)
            self.table.setRowCount(len(doc.variants))
            for r, (variant, _given) in enumerate(doc.variants.items()):
                values = doc.variant_values(variant)
                head = QTableWidgetItem(variant)
                head.setData(Qt.UserRole, variant)
                if variant == doc.variant:
                    font = head.font()
                    font.setBold(True)
                    head.setFont(font)
                self.table.setItem(r, 0, head)
                for c, n in enumerate(names, start=1):
                    item = QTableWidgetItem(f"{values[n]:g}")
                    item.setData(Qt.UserRole, variant)
                    self.table.setItem(r, c, item)
            self.table.resizeColumnsToContents()
        finally:
            self._filling = False
        if not names:
            self.note.setText("There are no variables yet: Variables (Ctrl+Shift+V) makes them, and a variant is a "
                              "set of their values.")
        elif not doc.variants:
            self.note.setText("No variants yet: set the variables, then Add keeps their values as a variant.")
        else:
            now = f"Now: <b>{doc.variant}</b>." if doc.variant else "The variables aren't one of these now."
            self.note.setText(f"{now} The Variant list on the Variables bar switches between them.")

    # -- changes (each one undo step)
    def _change(self, edit) -> bool:
        """Change the variants with edit(doc); if the variant in use changed, the model follows."""
        win = self.win
        doc = win.doc
        before = doc.to_dict()
        edit(doc)
        if doc.variant and doc.variant in doc.variants and doc.variant_values(doc.variant) != doc.variables:
            try:
                doc.follow_variables(doc.variant_values(doc.variant))
            except ValueError as e:
                doc.set_variants(before.get("variants"), before.get("variant"))
                QMessageBox.warning(win, "Variants", f"Not changed: {e}")
                self.refresh()
                return False
            win._undo.append(before)
            win._redo.clear()
            win.rebuild()
        else:
            win._undo.append(before)
            win._redo.clear()
            win.mark_dirty()
        self.refresh()
        return True

    def add(self, name: str | None = None) -> str:
        """A new variant with the variables' values now (it is then the one in use)."""
        doc = self.win.doc
        if name is None:
            k = len(doc.variants) + 1
            while f"Variant {k}" in doc.variants:
                k += 1
            name = f"Variant {k}"

        def edit(doc):
            doc.variants[name] = dict(doc.variables)
            doc.variant = name

        self._change(edit)
        return name

    def remove(self, name: str):
        if name not in self.win.doc.variants:
            return

        def edit(doc):
            del doc.variants[name]
            if doc.variant == name:
                doc.variant = ""

        self._change(edit)

    def rename(self, old: str, new: str) -> bool:
        new = new.strip()
        doc = self.win.doc
        if not new or new == old or new in doc.variants or old not in doc.variants:
            if new != old:
                self.win.statusBar().showMessage("A variant needs a name of its own.", 4000)
            self.refresh()
            return False

        def edit(doc):
            doc.variants = {(new if k == old else k): v for k, v in doc.variants.items()}
            if doc.variant == old:
                doc.variant = new

        return self._change(edit)

    def set_value(self, variant: str, variable: str, value: float) -> bool:
        def edit(doc):
            doc.variants[variant] = {**doc.variant_values(variant), variable: float(value)}

        return self._change(edit)

    def _edited(self, item: QTableWidgetItem):
        if self._filling:
            return
        variant = item.data(Qt.UserRole)
        if item.column() == 0:
            self.rename(variant, item.text())
            return
        variable = self.names()[item.column() - 1]
        try:
            value = float(_evaluate_expression(item.text().strip()))
        except Exception:
            self.win.statusBar().showMessage(f"{variable}: type a number (mm, or degrees for an angle).", 4000)
            self.refresh()
            return
        self.set_value(variant, variable, value)

    def _picked_variant(self) -> str | None:
        item = self.table.item(self.table.currentRow(), 0) if self.table is not None else None
        return item.data(Qt.UserRole) if item is not None else None

    def _use_picked(self):
        name = self._picked_variant()
        if name:
            self.win.use_variant(name)

    def _remove_picked(self):
        name = self._picked_variant()
        if name:
            self.remove(name)

    # -- exporting each
    def export_each(self, path: str | None = None) -> list[tuple[str, str, str]]:
        """Each variant as its own file: path's name with the variant's after it (part-M6.step…)."""
        win = self.win
        doc = win.doc
        if not doc.variants:
            QMessageBox.information(win, "Export each variant", "There are no variants yet (Add makes one).")
            return []
        if path is None:
            base = os.path.splitext(os.path.basename(win.path))[0] if win.path else "part"
            start = os.path.join(os.path.dirname(win.path or ""), base + ".step")
            path, _ = QFileDialog.getSaveFileName(self.dialog or win, "Export each variant (its name is added)",
                                                  start, FILTER)
            if not path:
                return []
        folder, name = os.path.split(path)
        base, ext = os.path.splitext(name)
        ext = ext.lower() if ext.lower() in (".step", ".stp", ".stl", ".3mf") else ".step"
        out = doc.export_variants(folder, base, ext)
        lines = [(f"{v}: {os.path.basename(p)}" + (f", but {why}" if why else "")) if p else
                 f"{v}: not exported ({why})" for v, p, why in out]
        QMessageBox.information(win, "Export each variant", "\n".join(lines))
        return out
