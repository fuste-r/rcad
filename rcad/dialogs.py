"""The variables dialog (every tool's own settings are in the settings bar along the bottom of the view)."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
)

from .units import MM
from .value_box import NumberField


class VariablesDialog(QDialog):
    def __init__(self, parent, variables: dict[str, float] | None = None):
        super().__init__(parent)
        self._vars = dict(variables or {})
        self.setWindowTitle("Expressions and Variables")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name_edit = QLineEdit()
        # mm like every variable; units, maths and earlier variables work (e.g. `2in`, `wall * 2`)
        self.value_edit = NumberField(None, "length", MM, self._vars, allow_empty=True)
        add_btn = QPushButton("Add")
        remove_btn = QPushButton("Remove")
        form.addRow("Variable", self.name_edit)
        form.addRow("Value", self.value_edit)
        form.addRow(add_btn, remove_btn)
        layout.addLayout(form)
        self.list = QListWidget()
        layout.addWidget(self.list)
        add_btn.clicked.connect(self._add)
        remove_btn.clicked.connect(self._remove)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        self.refresh()
        self.name_edit.setFocus()

    def refresh(self):
        self.list.clear()
        for name in self._vars:
            self.list.addItem(name)
        self.name_edit.clear()
        self.value_edit.clear()

    def _add(self):
        name = self.name_edit.text().strip()
        value = self.value_edit.value()
        if not name.isidentifier() or value is None:
            return
        new = name not in self._vars
        self._vars[name] = value
        if new:
            self.list.addItem(name)
        self.name_edit.clear()
        self.value_edit.clear()

    def _remove(self):
        item = self.list.currentItem()
        if item is None:
            return
        name = item.text()
        del self._vars[name]
        self.list.takeItem(self.list.row(item))
        self.refresh()

    def variables(self) -> dict[str, float]:
        return dict(self._vars)
