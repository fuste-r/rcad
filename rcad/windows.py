"""The look of rCad's own windows (Settings, Variables, 2D drawing, Materials…), the same for all of them: `sheet`
is their part of the style sheet, and `dress(dialog)` gives a finished one its spacing, drawn icons for the
symbols its buttons start with, plain tables, and at most one blue button (the one Enter presses)."""
from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPushButton, QTableWidget, QWidget

from . import icons
from .style import WARNING, ui

SYMBOLS = {"＋": "add", "🗑": "delete", "✓": "ok", "▶": "play", "✎": "text", "📤": "export", "💾": "save", "📏": "distance",
           "🔍": "search", "✒": "text", "✨": "rendered"}
EDGE, GAP = 16, 10  # px round a window's contents, and between them

# the small marks Qt's style sheets only take as picture files: (path, box size)
MARKS = {"tick": ("M3 6.4 L5.2 8.6 L9.2 3.8", 12), "some": ("M3 6 H9", 12), "down": ("M2.5 4.2 L6 7.8 L9.5 4.2", 12),
         "up": ("M2.5 7.8 L6 4.2 L9.5 7.8", 12)}
_folder: tempfile.TemporaryDirectory | None = None
_written: dict[tuple, str] = {}


def _mark(name: str, colour: str) -> str:
    """The picture of a mark in a colour, as a path for a style sheet ("" if it can't be written)."""
    global _folder
    if (name, colour) not in _written:
        try:
            if _folder is None:
                _folder = tempfile.TemporaryDirectory(prefix="rcad-ui-", ignore_cleanup_errors=True)
            d, box = MARKS[name]
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {box} {box}"><path d="{d}" fill="none" stroke="{colour}" '
                   'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>')
            r, path = QSvgRenderer(QByteArray(svg.encode())), os.path.join(_folder.name, f"{name}-{colour.strip('#')}")
            for scale, end in ((1, ".png"), (2, "@2x.png")):
                img = QImage(box * scale, box * scale, QImage.Format_ARGB32_Premultiplied)
                img.fill(Qt.transparent)
                p = QPainter(img)
                p.setRenderHint(QPainter.Antialiasing)
                r.render(p, QRectF(0, 0, box * scale, box * scale))
                p.end()
                if not img.save(path + end):
                    raise OSError(path)
            _written[name, colour] = (path + ".png").replace("\\", "/")
        except OSError:
            _written[name, colour] = ""
    return _written[name, colour]


def sheet(dark: bool) -> str:
    c = ui(dark)
    tick, some, down, up = (_mark(n, k) for n, k in (("tick", c.on_accent), ("some", c.on_accent), ("down", c.sub), ("up", c.sub)))
    out = f"""
QDialog QLabel {{ color: {c.text}; }}
QDialog QLabel[quiet="true"] {{ color: {c.sub}; }}
QDialog QLabel[heading="true"] {{ font-weight: 600; padding: 8px 0 0 0; }}
QDialog QLabel[wrong="true"] {{ color: {WARNING}; }}
QDialog QPushButton[symbol="true"] {{ padding: 5px 7px; }}
QDialogButtonBox {{ dialogbuttonbox-buttons-have-icons: 0; }}
QDialog QTabWidget::pane {{ border: none; border-top: 1px solid {c.line}; }}
QDialog QTabBar {{ qproperty-drawBase: 0; }}
QDialog QTabBar::tab {{ background: transparent; color: {c.sub}; border: none; border-bottom: 2px solid transparent; padding: 7px 14px; }}
QDialog QTabBar::tab:selected {{ color: {c.text}; border-bottom: 2px solid {c.accent}; }}
QDialog QTabBar::tab:hover:!selected {{ color: {c.text}; background: {c.hover}; }}
QDialog QTableWidget, QDialog QListWidget, QDialog QPlainTextEdit {{ color: {c.text}; background: {c.field}; border: 1px solid {c.line};
    border-radius: 6px; outline: none; }}
QDialog QPlainTextEdit {{ padding: 4px; selection-background-color: {c.accent}; selection-color: {c.on_accent}; }}
QDialog QPlainTextEdit:focus {{ border-color: {c.accent}; }}
QDialog QTableWidget::item {{ padding: 3px 8px; border: none; border-bottom: 1px solid {c.line}; }}
QDialog QListWidget::item {{ padding: 5px 7px; border-radius: 5px; }}
QDialog QListWidget {{ padding: 3px; }}
QDialog QListWidget::item:hover {{ background: {c.hover}; }}
QDialog QTableWidget::item:selected, QDialog QListWidget::item:selected {{ background: {c.selected}; color: {c.text}; }}
QDialog QHeaderView {{ background: transparent; border: none; }}
QDialog QHeaderView::section {{ background: {c.panel}; color: {c.sub}; border: none; border-bottom: 1px solid {c.line}; padding: 6px 11px; }}
QDialog QScrollArea {{ background: transparent; border: none; }}
QDialog QComboBox, QDialog QAbstractSpinBox {{ color: {c.text}; background: {c.field}; border: 1px solid {c.line}; border-radius: 6px;
    padding: 4px 7px; min-height: 18px; }}
QDialog QComboBox:hover, QDialog QAbstractSpinBox:hover {{ border-color: {c.sub}; }}
QDialog QComboBox:focus, QDialog QAbstractSpinBox:focus {{ border-color: {c.accent}; }}
QDialog QComboBox:disabled, QDialog QAbstractSpinBox:disabled {{ color: {c.faint}; background: transparent; }}
QDialog QComboBox QAbstractItemView {{ color: {c.text}; background: {c.panel}; border: 1px solid {c.line}; outline: none;
    selection-background-color: {c.selected}; selection-color: {c.text}; }}
QDialog QComboBox QLineEdit, QDialog QAbstractSpinBox QLineEdit {{ background: transparent; }}
"""
    if down and up:  # (without the pictures Qt's own arrows and ticks stay)
        out += f"""
QDialog QComboBox::drop-down {{ border: none; width: 22px; }}
QDialog QComboBox::down-arrow {{ image: url("{down}"); width: 12px; height: 12px; }}
QDialog QAbstractSpinBox::up-button, QDialog QAbstractSpinBox::down-button {{ border: none; background: transparent; width: 18px; }}
QDialog QAbstractSpinBox::up-arrow {{ image: url("{up}"); width: 10px; height: 10px; }}
QDialog QAbstractSpinBox::down-arrow {{ image: url("{down}"); width: 10px; height: 10px; }}
"""
    if tick and some:
        for box in ("QDialog QCheckBox::indicator", "QDialog QTableWidget::indicator"):
            out += f"""
{box} {{ width: 14px; height: 14px; border: 1px solid {c.sub}; border-radius: 4px; background: {c.field}; }}
{box}:hover {{ border-color: {c.accent}; }}
{box}:checked {{ background: {c.accent}; border-color: {c.accent}; image: url("{tick}"); }}
{box}:indeterminate {{ background: {c.accent}; border-color: {c.accent}; image: url("{some}"); }}
{box}:disabled {{ background: transparent; border-color: {c.line}; }}
{box}:checked:disabled {{ background: {c.faint}; border-color: {c.faint}; }}
"""
    return out + "\nQDialog QCheckBox { spacing: 7px; }\n"


def quiet(label: QLabel) -> QLabel:
    """A label of side remarks: wrapped, in the quieter colour."""
    label.setProperty("quiet", True)
    label.setWordWrap(True)
    return label


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setIndent(0)
    label.setProperty("heading", True)
    return label


def _draw(b: QPushButton):
    name = b.property("drawn")
    white = b.isDefault() and b.isEnabled()
    b.setIcon(icons.icon(name, "#ffffff", "#ffffff") if white else icons.icon(name))


def dress(d: QDialog, primary: QPushButton | None = None) -> QDialog:
    """Give a window that has all it holds the common look. `primary`: its blue button, if it has one beside
    those of a QDialogButtonBox (whose OK or Save is blue by itself)."""
    if d.layout() is not None:
        d.layout().setContentsMargins(EDGE, EDGE, EDGE, EDGE - 2)
        d.layout().setSpacing(GAP)
    for box in d.findChildren(QDialogButtonBox):
        for b in box.buttons():
            b.setIcon(QIcon())  # (the desktop's own, dark on the blue)
            if box.buttonRole(b) == QDialogButtonBox.RejectRole:
                b.setAutoDefault(False)
                b.setDefault(False)
    for b in d.findChildren(QPushButton):
        if not isinstance(b.parentWidget(), QDialogButtonBox):  # (or Qt makes whichever comes first the default)
            b.setAutoDefault(False)
            b.setDefault(b is primary)
        symbol, _, words = b.text().partition(" ")
        if symbol in SYMBOLS:
            b.setText(words)
            b.setIconSize(QSize(16, 16))
            b.setProperty("drawn", SYMBOLS[symbol])
            b.setProperty("symbol", not words)
            if not words and not b.accessibleName():
                b.setAccessibleName(b.toolTip())
            _draw(b)
    for t in d.findChildren(QTableWidget):
        t.setShowGrid(False)
        t.verticalHeader().setDefaultSectionSize(30)
        t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        t.horizontalHeader().setHighlightSections(False)
        t.setSelectionBehavior(QTableWidget.SelectRows)
    return d


def recolour(win: QWidget):
    """The drawn icons of the windows' buttons again, after a change of theme."""
    for b in win.findChildren(QPushButton):
        if b.property("drawn"):
            _draw(b)
