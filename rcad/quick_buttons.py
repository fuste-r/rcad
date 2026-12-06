"""Quick buttons: the likeliest next tools for the current selection, placed beside it.

Two tool buttons, then Delete when something can be deleted, then More (⋯) with every
other tool that fits the selection. The owner sets ``anchor`` (a world point) and the
view keeps the buttons next to it as the camera moves.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMenu, QToolButton, QWidget

from . import icons

# (label, slot, tooltip)
Tool = tuple[str, Callable[[], None], str]

STYLE = (
    "#quickButtons { background: transparent; }"
    "#quickButtons QToolButton { color: #ffffff; background: rgba(32,34,40,215); "
    "  border: 1px solid rgba(255,255,255,45); border-radius: 13px; padding: 3px 10px 3px 8px; }"
    "#quickButtons QToolButton:hover { background: rgba(70,110,200,230); }"
    "#quickButtons QToolButton#delete:hover { background: rgba(200,60,60,230); }"
    "#quickButtons QToolButton::menu-indicator { image: none; width: 0; }"
)


class QuickButtons(QFrame):
    hovered = Signal(str)  # the label of the tool the pointer is on ("": none), for hover previews

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("quickButtons")
        self.setStyleSheet(STYLE)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self.anchor = None  # world point the buttons sit beside
        self.key = None  # what they were built for, to skip rebuilding the same set
        self.buttons: list[QToolButton] = []
        self.more_menu: QMenu | None = None
        self._hovering = ""
        self.hide()

    def set_tools(self, key, anchor, primary: list[Tool], more: list[Tool], delete: Tool | None):
        """Show buttons for a selection; `key` identifies it so an unchanged one isn't rebuilt."""
        self.anchor = anchor
        if key == self.key and self.buttons:
            return
        self._clear()
        self.key = key
        for tool in primary:
            self._button(tool)
        if delete is not None:
            self._button(delete).setObjectName("delete")
        if more:
            b = QToolButton(self)
            b.setText("⋯")
            b.setToolTip("More tools for this selection")
            b.setPopupMode(QToolButton.InstantPopup)
            self.more_menu = QMenu(b)
            for label, slot, tip in more:
                a = QAction(label, self.more_menu)
                a.setToolTip(tip)
                a.triggered.connect(lambda _=False, s=slot: s())
                a.hovered.connect(lambda label=label: self._hover(label))
                self.more_menu.addAction(a)
            self.more_menu.aboutToHide.connect(lambda: self._hover(""))
            b.setMenu(self.more_menu)
            self._layout.addWidget(b)
            self.buttons.append(b)
        self.adjustSize()

    def clear(self):
        self._clear()
        self.anchor = None
        self.key = None
        self.hide()

    def labels(self) -> list[str]:
        """The tools' names as given (with their symbols)."""
        return [b.property("label") or b.text() for b in self.buttons]

    def _button(self, tool: Tool) -> QToolButton:
        label, slot, tip = tool
        b = QToolButton(self)
        b.setProperty("label", label)
        key = icons.for_action(label)
        if key is not None:  # its drawn icon (white, over the view) and its name without the symbol
            b.setIcon(icons.icon(key, "#ffffff", "#8fc1ff"))
            b.setIconSize(QSize(16, 16))
            b.setText(icons.label(label))
            b.setToolButtonStyle(Qt.ToolButtonIconOnly if not any(ch.isalnum() for ch in label)
                                 else Qt.ToolButtonTextBesideIcon)
        else:
            b.setText(label)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False, s=slot: s())
        b.installEventFilter(self)
        self._layout.addWidget(b)
        self.buttons.append(b)
        return b

    def _hover(self, label: str):
        if label != self._hovering:
            self._hovering = label
            self.hovered.emit(label)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if isinstance(obj, QToolButton) and obj in self.buttons:
            if event.type() == QEvent.Enter:
                self._hover(obj.property("label") or obj.text())
            elif event.type() == QEvent.Leave:
                self._hover("")
        return False

    def _clear(self):
        self._hover("")
        for b in self.buttons:
            self._layout.removeWidget(b)
            b.hide()
            b.deleteLater()
        self.buttons = []
        self.more_menu = None

    def place(self, x: float, y: float):
        """Sit just right of screen point (x, y), kept inside the view."""
        p = self.parentWidget()
        self.adjustSize()
        nx = min(int(x) + 26, max(p.width() - self.width() - 4, 0))
        ny = min(max(int(y) - self.height() // 2, 4), max(p.height() - self.height() - 64, 0))
        self.move(nx, ny)
        self.show()
        self.raise_()
