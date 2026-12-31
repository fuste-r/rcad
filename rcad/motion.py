"""Small movements of the cards over the view: they rise into place rather than appear."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

RISE_PX, RISE_MS = 14, 160


def rise(w: QWidget):
    """Slide `w` up the last few pixels to where it is (at once where nobody is watching: headless)."""
    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        return
    end = w.pos()
    a = getattr(w, "_rising", None)
    if a is None:
        a = w._rising = QPropertyAnimation(w, b"pos", w)
        a.setDuration(RISE_MS)
        a.setEasingCurve(QEasingCurve.OutCubic)
    a.stop()
    a.setStartValue(end + QPoint(0, RISE_PX))
    a.setEndValue(end)
    a.start()


def settle(w: QWidget):
    """Stop `w` rising: it is about to be put somewhere."""
    a = getattr(w, "_rising", None)
    if a is not None:
        a.stop()
