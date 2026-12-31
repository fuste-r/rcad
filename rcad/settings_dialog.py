"""File → Settings… (Ctrl+,): rCad's own settings, kept between runs.

General: the theme, the units new projects start in, and how often unsaved work is copied for
recovery after a crash. Keys: every single-key shortcut of the model and the sketch, and the window's
Ctrl shortcuts (Save, Undo…), each changed by typing in its Key cell: a key another one already uses
is refused (and says which), Reset puts them all back. The cheat sheet (? or F1) lists them as they
are now."""
from __future__ import annotations

import json

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget)

from . import shortcuts, windows
from .units import UNITS

WHERE = {"model": "Model", "sketch": "Sketch", "both": "Both"}
AUTOSAVE_MINUTES = 1


def settings() -> QSettings:
    return QSettings("rcad", "rcad")


def autosave_minutes() -> int:
    try:
        return min(max(int(settings().value("autosave_minutes", AUTOSAVE_MINUTES)), 1), 60)
    except (TypeError, ValueError):
        return AUTOSAVE_MINUTES


def new_units() -> str:
    u = str(settings().value("new_units", "mm"))
    return u if u in UNITS else "mm"


def menu_keys() -> dict[str, str]:
    """The window's Ctrl shortcuts as changed: {action name: key sequence text}."""
    try:
        saved = json.loads(str(settings().value("menu_keys", "{}")))
    except (TypeError, ValueError):
        return {}
    return {str(k): str(v) for k, v in saved.items()} if isinstance(saved, dict) else {}


def apply_menu_keys(win):
    """Give the window's actions their keys: the user's where changed, else their own."""
    keys = menu_keys()
    for name, (action, default) in win.key_actions.items():
        action.setShortcut(QKeySequence(keys.get(name, default)))


class SettingsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Settings")
        tabs = QTabWidget(self)
        tabs.addTab(self._general(), "General")
        tabs.addTab(self._keys(), "Keys")
        self.tabs = tabs
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        close = QDialogButtonBox(QDialogButtonBox.Close, self)
        close.rejected.connect(self.close)
        lay.addWidget(close)
        windows.dress(self)
        self.resize(740, 560)

    # -- general
    def _general(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.theme = QComboBox(page)
        self.theme.addItems(["System", "Light", "Dark"])
        self.theme.setCurrentText(str(settings().value("theme", "system")).title())
        self.theme.currentTextChanged.connect(lambda t: self.win.set_theme(t.lower()))
        form.addRow("Theme", self.theme)
        self.units = QComboBox(page)
        for name in UNITS:
            self.units.addItem({"mm": "Millimetres", "in": "Inches"}.get(name, name), name)
        self.units.setCurrentIndex(max(self.units.findData(new_units()), 0))
        self.units.currentIndexChanged.connect(lambda _k: settings().setValue("new_units", self.units.currentData()))
        form.addRow("New projects in", self.units)
        self.autosave = QSpinBox(page)
        self.autosave.setRange(1, 60)
        self.autosave.setSuffix(" min")
        self.autosave.setValue(autosave_minutes())
        self.autosave.valueChanged.connect(self._autosave_changed)
        form.addRow("Copy unsaved work every", self.autosave)
        note = QLabel("The copy is for recovery after a crash: rCad offers it in the corner of the view the next time it "
                      "starts, and in File → Recover unsaved work.", page)
        form.addRow("", windows.quiet(note))
        form.setContentsMargins(4, 18, 4, 4)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        for w in (self.theme, self.units, self.autosave):
            w.setMinimumWidth(200)
        return page

    def _autosave_changed(self, minutes: int):
        settings().setValue("autosave_minutes", int(minutes))
        self.win.autosave_timer.setInterval(int(minutes) * 60_000)

    # -- keys
    def _keys(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 14, 0, 0)
        lay.addWidget(windows.quiet(QLabel("Double-click a key to change it: a letter, Shift+ a letter or Delete for the "
                                           "single keys; Ctrl+ (or Alt+) a key for the window's.", page)))
        self.table = QTableWidget(0, 3, page)
        self.table.setHorizontalHeaderLabels(["Where", "What", "Key"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.itemChanged.connect(self._key_edited)
        lay.addWidget(self.table, 1)
        self.note = QLabel(page)
        self.note.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.note, 1)
        reset = QPushButton("Reset to the defaults", page)
        reset.clicked.connect(self.reset_keys)
        row.addWidget(reset)
        lay.addLayout(row)
        self._fill()
        return page

    def _fill(self):
        self._filling = True
        try:
            rows = []
            for m, k, what, action in shortcuts.current():
                rows.append((WHERE[m], what, k, ("single", m, action) if shortcuts.changeable((m, k, what, action))
                             else None))
            keys = menu_keys()
            for name, (action, default) in self.win.key_actions.items():
                rows.append(("Window", name, keys.get(name, default), ("menu", name)))
            self.table.setRowCount(len(rows))
            for r, (where, what, key, ident) in enumerate(rows):
                for c, text in enumerate((where, what, key)):
                    item = QTableWidgetItem(text)
                    if c < 2 or ident is None:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setData(Qt.UserRole, ident)
                    self.table.setItem(r, c, item)
            self.table.setColumnWidth(0, 80)
            self.table.setColumnWidth(2, 104)
        finally:
            self._filling = False

    def _key_edited(self, item: QTableWidgetItem):
        if self._filling or item.column() != 2:
            return
        ident = item.data(Qt.UserRole)
        if ident is None:
            return
        why = self.set_key(ident, item.text())
        self.note.setText(why or "Changed.")
        self._fill()

    def set_key(self, ident: tuple, text: str) -> str | None:
        """Change one key (ident: ("single", mode, action) or ("menu", name)); None if done, else why not."""
        if ident[0] == "single":
            why = shortcuts.set_key(ident[1], ident[2], text)
            self.win.refresh_tips()
            return why
        name = ident[1]
        seq = QKeySequence(text.strip())
        words = seq.toString()
        if seq.isEmpty() or seq.count() != 1:
            return "Type one key with Ctrl or Alt (Ctrl+S, say)."
        combo = seq[0]
        mods = combo.keyboardModifiers()
        if not mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier) and not \
                Qt.Key_F2 <= combo.key() <= Qt.Key_F12:
            return "A window shortcut needs Ctrl or Alt (single keys work in the view, above)."
        for other, (action, default) in self.win.key_actions.items():
            if other != name and action.shortcut().toString() == words:
                return f"{words} already does: {other}"
        keys = menu_keys()
        if words == self.win.key_actions[name][1]:
            keys.pop(name, None)
        else:
            keys[name] = words
        settings().setValue("menu_keys", json.dumps(keys))
        apply_menu_keys(self.win)
        return None

    def reset_keys(self):
        shortcuts.reset()
        self.win.refresh_tips()
        settings().setValue("menu_keys", "{}")
        apply_menu_keys(self.win)
        self.note.setText("All keys are back to their defaults.")
        self._fill()
