"""Finding a tool by its name, or by what it does: Ctrl+F (or / in the view) opens a box at the top of the
view; the tools that fit are listed as you type, each with where it is in the ribbon and its key, and Enter
starts the first (or the one picked with the arrows)."""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QRect, QSize, Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (QFrame, QLabel, QLineEdit, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate,
                               QVBoxLayout)

from . import icons, motion, shortcuts
from .style import card

ROWS, ROW_H, WIDTH = 8, 34, 480
WHERE, KEY = Qt.UserRole + 1, Qt.UserRole + 2
# other words people use for a tool
ALSO = {"Extrude": "pad boss add", "Cut": "subtract pocket remove slot extrude", "Push/Pull": "press move face",
        "Fillet": "round radius", "Chamfer": "bevel", "Shell": "hollow", "Combine bodies": "boolean join merge union subtract intersect",
        "Pattern": "array repeat copy", "Mirror step": "reflect symmetry", "Mirror body": "reflect symmetry",
        "Hole": "drill screw bore", "Plane": "datum reference workplane", "Axis": "datum reference",
        "Sweep": "path pipe", "Section": "cross cut view", "Fit": "zoom all", "Mass": "weight volume density",
        "Move body": "translate rotate", "Interference": "overlap collision clash", "Import…": "stl step 3mf open",
        "Export…": "stl step 3mf save print", "Dimension": "size measure", "Distance": "dimension size length",
        "Project": "convert include edges", "Lettering": "text engrave emboss", "Text": "letters font",
        "Component…": "insert assembly part", "Standard part…": "screw bolt nut washer bearing fastener",
        "2D drawing…": "sheet pdf print dxf", "Undo": "back", "Settings…": "preferences options theme",
        "Offset": "parallel", "Trim": "cut", "Rectangle": "box square"}


class Row(QStyledItemDelegate):
    """A tool's row: its icon and name, and quietly at the right where it is and its key."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(100, ROW_H)

    def paint(self, painter, option, index):
        painter.save()
        r = option.rect
        if option.state & QStyle.State_Selected:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 30))
            painter.setRenderHint(painter.RenderHint.Antialiasing)
            painter.drawRoundedRect(r.adjusted(2, 1, -2, -1), 6, 6)
        icon = index.data(Qt.DecorationRole)
        if icon is not None and not icon.isNull():
            icon.paint(painter, QRect(r.left() + 10, r.top() + (r.height() - 18) // 2, 18, 18))
        painter.setPen(QColor("#ffffff"))
        room, fm = r.adjusted(38, 0, -12, 0), painter.fontMetrics()
        name = index.data(Qt.DisplayRole)
        painter.drawText(room, Qt.AlignVCenter | Qt.AlignLeft, name)
        key, where = index.data(KEY) or "", index.data(WHERE) or ""
        right = room.right()
        if key:
            w = fm.horizontalAdvance(key) + 12
            chip = QRect(right - w, r.top() + (r.height() - 20) // 2, w, 20)
            painter.setBrush(QColor(255, 255, 255, 22))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(chip, 4, 4)
            painter.setPen(QColor(225, 230, 238))
            painter.drawText(chip, Qt.AlignCenter, key)
        painter.setPen(QColor(160, 168, 180))
        if where and fm.horizontalAdvance(name) + fm.horizontalAdvance(where) + 120 < room.width():
            painter.drawText(QRect(room.left(), r.top(), right - 90 - room.left(), r.height()), Qt.AlignVCenter | Qt.AlignRight, where)
        painter.restore()


def fit(query: str, name: str, also: str = "", tip: str = "") -> int | None:
    """How well a tool fits what is typed (0 best), or None if it doesn't: every word typed must start a word
    of its name, one of its other names, or a word of what it does."""
    words = query.lower().split()
    names, others, said = (re.findall(r"[\w/]+", t.lower()) for t in (name, also, tip))
    total = 0
    if name.lower().startswith(query.lower().strip()):
        return 0
    for w in words:
        if any(n.startswith(w) for n in names):
            total += 1
        elif w in name.lower():
            total += 2
        elif any(n.startswith(w) for n in others):
            total += 3
        elif len(w) > 2 and any(n.startswith(w) for n in said):
            total += 6
        else:
            return None
    return total


class ToolSearch(QFrame):
    """The box and its list. Owner: the main window (win.tool_search)."""

    def __init__(self, win):
        super().__init__(win.view)
        self.win = win
        self.setObjectName("toolSearch")
        self.setStyleSheet(card("toolSearch") + "#toolSearch QListWidget { background: transparent; border: none; outline: none; }"
                           "#toolSearch QLineEdit { padding: 7px 9px; font-size: 11pt; }")
        col = QVBoxLayout(self)
        col.setContentsMargins(8, 8, 8, 8)
        col.setSpacing(6)
        self.box = QLineEdit(self)
        self.box.setPlaceholderText("Find a tool: its name, or what it does")
        self.box.textChanged.connect(self.fill)
        self.box.installEventFilter(self)
        self.list = QListWidget(self)
        self.list.setItemDelegate(Row(self.list))
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setMouseTracking(True)
        self.list.itemEntered.connect(self.list.setCurrentItem)
        self.list.itemClicked.connect(self.run)
        self.none = QLabel(self)
        self.none.setObjectName("more")
        self.none.setWordWrap(True)
        for w in (self.box, self.list, self.none):
            col.addWidget(w)
        win.view.installEventFilter(self)
        self.hide()

    # -- what there is
    def tools(self, page: str) -> list[tuple[str, str, str, QAction]]:
        """(name, where it is, its key, its action) for every tool that works in this mode now."""
        out = []
        for p, where, a in self.win.ribbon.tools():
            if p == page:
                name = icons.label(a.text())
                out.append((name, where, shortcuts.key_of(page, name), a))
        header = [("File", a) for a in self.win.ribbon.file_menu.actions()] + [("", a) for a, _k in self.win.key_actions.values()]
        seen = {id(t[3]) for t in out}
        for where, a in header:
            if a.text() and not a.isSeparator() and a.menu() is None and id(a) not in seen and a is not self._me():
                seen.add(id(a))
                out.append((icons.label(a.text()), where, a.shortcut().toString(), a))
        return [t for t in out if t[3].isEnabled()]

    def _me(self) -> QAction:
        return self.win.key_actions["Find a tool"][0]

    def found(self, query: str, page: str | None = None) -> list[tuple[str, str, str, QAction]]:
        """The tools that fit `query`, best first; with nothing typed, the first tab's."""
        page = page or self.win.mode
        tools = self.tools(page)
        if not query.strip():
            first = self.win.ribbon.groups[(page, self.win.ribbon.tabs_of[page][0])].menu().actions()
            by = {id(t[3]): t for t in tools}
            return [by[id(a)] for a in first if id(a) in by]
        scored = []
        for k, t in enumerate(tools):
            said = t[3].property("tip") or t[3].toolTip()
            s = fit(query, t[0], ALSO.get(t[0], ""), shortcuts.plain_tip(said))
            if s is not None:
                scored.append((s, k, t))
        return [t for _s, _k, t in sorted(scored, key=lambda x: x[:2])]

    # -- the list
    def fill(self, *_):
        query = self.box.text()
        self.list.clear()
        found = self.found(query)
        for name, where, key, a in found:
            item = QListWidgetItem(name.rstrip("…"))
            item.setData(Qt.UserRole, a)
            item.setData(WHERE, where)
            item.setData(KEY, key)
            pic = a.property("icon_key") or icons.for_action(a.text())
            if pic:
                item.setIcon(icons.icon(pic, "#ffffff", "#8fc1ff"))
            item.setToolTip(shortcuts.plain_tip(a.property("tip") or a.toolTip()))
            self.list.addItem(item)
        self.list.setCurrentRow(0)
        self.list.setVisible(bool(found))
        self.list.setFixedHeight(min(len(found), ROWS) * ROW_H + 2)
        self.none.setVisible(not found)
        if not found:
            other = "model" if self.win.mode == "sketch" else "sketch"
            there = [t[0].rstrip("…") for t in self.found(query, other)[:3]]
            place = "in a sketch" if other == "sketch" else "outside the sketch"
            self.none.setText(f"No tool like that here. {', '.join(there)}: {place}." if there else "No tool like that.")
        self._place()

    def open(self):
        self.win.cheat_sheet.hide()
        self.box.clear()
        self.fill()
        self.show()
        self.raise_()
        self._place()
        self.box.setFocus()
        motion.rise(self)

    def close_box(self):
        if not self.isHidden():
            self.hide()
            self.win.view.setFocus()

    def run(self, item: QListWidgetItem | None = None):
        item = item or self.list.currentItem()
        if item is None:
            return
        action = item.data(Qt.UserRole)
        self.close_box()
        action.trigger()

    def _place(self):
        p = self.parentWidget()
        motion.settle(self)
        self.setFixedWidth(max(min(WIDTH, p.width() - 24), 160))
        self.adjustSize()
        self.move((p.width() - self.width()) // 2, 12)

    def eventFilter(self, obj, event) -> bool:
        if obj is not self.box:
            if event.type() == QEvent.Resize and not self.isHidden():
                self._place()
            return False
        if event.type() == QEvent.FocusOut and event.reason() not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason):
            self.hide()
        elif event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Escape:
            event.accept()  # (or Esc would go to the window's own)
            return True
        elif event.type() == QEvent.KeyPress:
            k = event.key()
            if k == Qt.Key_Escape:
                self.close_box()
                return True
            if k in (Qt.Key_Return, Qt.Key_Enter):
                self.run()
                return True
            if k in (Qt.Key_Down, Qt.Key_Up) and self.list.count():
                step = 1 if k == Qt.Key_Down else -1
                self.list.setCurrentRow((self.list.currentRow() + step) % self.list.count())
                return True
        return False
