"""The variables dialog (every tool's own settings are in the settings bar along the bottom of the view)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import windows
from .units import MM
from .value_box import NumberField


class VariablesDialog(QDialog):
    """The project's variables and their values, each changed in its cell; new ones are typed below."""

    def __init__(self, parent, variables: dict[str, float] | None = None):
        super().__init__(parent)
        self._vars = dict(variables or {})
        self._filling = False
        self.setWindowTitle("Variables")
        layout = QVBoxLayout(self)
        layout.addWidget(windows.quiet(QLabel(
            "Use a variable by its name in any size: wall * 2. Change its value here and everything made with it follows.")))
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Name", "Value (mm or °)"])
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemChanged.connect(self._edited)
        self.table.itemSelectionChanged.connect(lambda: self.remove_button.setEnabled(self._picked() is not None))
        layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("New name")
        # mm like every variable; units, maths and earlier variables work (e.g. `2in`, `wall * 2`)
        self.value_edit = NumberField(None, "length", MM, self._vars, allow_empty=True)
        self.value_edit.setPlaceholderText("Value: 3, 2in…")
        add_btn = QPushButton("＋ Add")
        add_btn.setToolTip("Add this variable (Enter)")
        self.remove_button = QPushButton("🗑")
        self.remove_button.setToolTip("Remove the picked variable")
        self.remove_button.setEnabled(False)
        row.addWidget(self.name_edit, 1)
        row.addWidget(self.value_edit, 1)
        row.addWidget(add_btn)
        row.addWidget(self.remove_button)
        layout.addLayout(row)
        self.note = QLabel()
        self.note.setProperty("wrong", True)
        self.note.setWordWrap(True)
        self.note.hide()
        layout.addWidget(self.note)
        add_btn.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        windows.dress(self)
        self.resize(460, 400)
        self.refresh()
        self.name_edit.setFocus()

    def refresh(self):
        self._filling = True
        self.table.setRowCount(len(self._vars))
        for r, (name, value) in enumerate(self._vars.items()):
            what = QTableWidgetItem(name)
            what.setFlags(what.flags() & ~Qt.ItemIsEditable)  # (the sizes that use it know it by this name)
            self.table.setItem(r, 0, what)
            self.table.setItem(r, 1, QTableWidgetItem(f"{value:.10g}"))
        self._filling = False

    def _say(self, text: str = "") -> bool:
        self.note.setText(text)
        self.note.setVisible(bool(text))
        return not text

    def _add(self) -> bool:
        """Add what is typed below the table. False, saying why, if it can't be."""
        name = self.name_edit.text().strip()
        value = self.value_edit.value()
        if not name.isidentifier():
            return self._say("A name is letters, digits and _, and starts with a letter." if name else "Type a name first.")
        if value is None:
            return self._say(f"Type a value for {name}: a number, or a sum of numbers and other variables.")
        self._vars[name] = value
        self.name_edit.clear()
        self.value_edit.clear()
        self.refresh()
        self.name_edit.setFocus()
        return self._say()

    def _edited(self, item: QTableWidgetItem):
        if self._filling:
            return
        name = self.table.item(item.row(), 0).text()
        typed = NumberField(None, "length", MM, self._vars)
        typed.setText(item.text())
        value = typed.value()
        if value is None:
            self._say(f"{name} is as it was: {item.text().strip() or 'nothing'} isn't a value.")
        else:
            self._vars[name] = value
            self._say()
        self._filling = True
        item.setText(f"{self._vars[name]:.10g}")
        self._filling = False

    def _picked(self) -> str | None:
        rows = {i.row() for i in self.table.selectedItems()}
        return self.table.item(min(rows), 0).text() if rows else None

    def _remove(self):
        name = self._picked()
        if name is not None:
            del self._vars[name]
            self.refresh()
            self.table.setCurrentItem(None)
            self.table.clearSelection()  # (or the next one would be picked, and go with another press)

    def keyPressEvent(self, e):
        """Enter while a new variable is typed adds it; otherwise it is OK."""
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and (self.name_edit.text().strip() or self.value_edit.text().strip()):
            if self.name_edit.hasFocus() and not self.value_edit.text().strip():
                self.value_edit.setFocus()
            else:
                self._add()
            return
        super().keyPressEvent(e)

    def accept(self):
        """OK keeps a variable that is typed but not added yet, too."""
        if (self.name_edit.text().strip() or self.value_edit.text().strip()) and not self._add():
            return
        super().accept()

    def variables(self) -> dict[str, float]:
        return dict(self._vars)
