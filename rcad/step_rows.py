"""How the History panel's rows read: a step's name, then its sizes and what it was made from in quieter
text ("Extrude · 14 mm · from Base")."""
from __future__ import annotations

import re

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QTextCharFormat, QTextLayout, QTextOption
from PySide6.QtWidgets import QApplication, QStyle, QStyledItemDelegate, QStyleOptionViewItem

SEP = " · "  # between a row's name and its details
_BUILT = re.compile(r"^(?P<what>[^(]+?) \((?P<how>.*)\) of (?P<of>.+)$")


def called(doc, i: int) -> str:
    """What step i is called where another step names it: by its own name, or by its kind (and its number
    when others are of that kind too)."""
    if not 0 <= i < len(doc.features):
        return "a missing step"
    f = doc.features[i]
    if f.name:
        return f.name
    kind = f.kind.replace("_", " ").capitalize()
    alike = sum(1 for g in doc.features if g.kind == f.kind and not g.name)
    return f"{kind} (step {i + 1})" if alike > 1 else kind


def details(doc, i: int, unit) -> str:
    """Step i in words, without its own name: "Extrude · 14 mm · from Base"."""
    f = doc.features[i]
    if f.kind == "sketch":
        return {"unsolved": "", "fully constrained": "fully defined"}.get(f.sketch.status, f.sketch.status)
    text = re.sub(r"(?:\b(?:plane|axis) )?#(\d+)", lambda m: called(doc, int(m[1])), f.label(unit))
    text = re.sub(r"(\d) x (\d)", r"\1 × \2", text)
    text = re.sub(r"(\d) deg\b", r"\1°", text)
    text = re.sub(r"\b(\d+) ((?:\w+ )?\w+)\((e?s)\)", lambda m: f"{m[1]} {m[2]}{'' if m[1] == '1' else m[3]}", text)
    text = re.sub(r" x(\d+)$", lambda m: "" if m[1] == "1" else f" × {m[1]}", text)
    m = _BUILT.match(text)
    return SEP.join((m["what"], m["how"], f"from {m['of']}")) if m else text


def title(doc, i: int, unit) -> str:
    """Step i's row: its name if it has one, then its details."""
    f, said = doc.features[i], details(doc, i, unit)
    if f.name:
        return f.name + (SEP + said if said else "")
    return said or f.kind.capitalize()


class StepDelegate(QStyledItemDelegate):
    """Draws what follows a row's first " · " in quieter text. (The text is wrapped, never cut off.)"""

    quiet = QColor("#9aa2af")

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        cut = text.find(SEP)
        if cut < 0 or index.data(Qt.ForegroundRole) is not None:  # (failed, off or rolled back: one colour)
            super().paint(painter, option, index)
            return
        style = opt.widget.style() if opt.widget else QApplication.style()
        room = style.subElementRect(QStyle.SE_ItemViewItemText, opt, opt.widget)
        opt.text = ""
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        margin = style.pixelMetric(QStyle.PM_FocusFrameHMargin, None, opt.widget) + 1
        room = room.adjusted(margin, 0, -margin, 0)
        layout = QTextLayout(text, opt.font)
        wrap = QTextOption()
        wrap.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(wrap)
        fmt = QTextLayout.FormatRange()
        fmt.start, fmt.length = cut, len(text) - cut
        look = QTextCharFormat()
        look.setForeground(self.quiet)
        fmt.format = look
        layout.setFormats([fmt])
        layout.beginLayout()
        y = 0.0
        while (line := layout.createLine()).isValid():
            line.setLineWidth(room.width())
            line.setPosition(QPointF(0, y))
            y += line.height()
        layout.endLayout()
        painter.save()
        painter.setPen(opt.palette.text().color())
        layout.draw(painter, QPointF(room.left(), room.top() + max((room.height() - y) / 2, 0)))
        painter.restore()
