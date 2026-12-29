"""Offering unsaved work back after a crash without stopping anyone: a small notice in the corner of
the view when rCad starts, and File → Recover unsaved work, which lists every copy kept.

The notice never takes the keyboard. It fades at the first change made, and is there again the next
time rCad starts; ✕ puts it away for good. Neither deletes anything: a copy goes when its work is
restored and saved, when it is deleted from the menu, or KEEP_DAYS after it was first offered.

An object of its own (MainWindow.recovery) that reaches the window through `win`."""
from __future__ import annotations

import time

from PySide6.QtCore import QEvent, QPropertyAnimation, Qt
from PySide6.QtWidgets import (QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton,
                               QToolButton, QVBoxLayout)

from . import icons
from .recovery import KEEP_DAYS, Recovery, find_recoveries

MENU_TEXT = "Recover unsaved work"
FADE_MS = 500


def when(t: float, now: float | None = None) -> str:
    """A time as said of a recent file: "today 14:32", "yesterday 09:05", else the date and time."""
    now = time.time() if now is None else now
    day = time.localtime(t)[:3]
    clock = time.strftime("%H:%M", time.localtime(t))
    if day == time.localtime(now)[:3]:
        return f"today {clock}"
    if day == time.localtime(now - 86400)[:3]:
        return f"yesterday {clock}"
    return time.strftime("%Y-%m-%d ", time.localtime(t)) + clock


def card_style(name: str) -> str:
    """The look of a notice in the view's corner, for the widget with this object name."""
    return (f"#{name} {{ background: rgba(28,30,36,235); border: 1px solid rgba(255,255,255,50); border-radius: 10px; }}"
            f"#{name} QLabel {{ color: #e8e8ec; }}"
            f"#{name} QLabel#more {{ color: #aeb4c2; font-size: 11px; }}"
            f"#{name} QPushButton {{ color: #ffffff; background: rgba(255,255,255,30);"
            "  border: 1px solid rgba(255,255,255,60); border-radius: 4px; padding: 3px 10px; }"
            f"#{name} QPushButton:hover {{ background: rgba(70,110,200,230); }}"
            f"#{name} QToolButton {{ color: #ffffff; border: none; padding: 0 4px; }}")


class RecoveryNotice(QFrame):
    """The card in the view's bottom left corner."""

    def __init__(self, parent, tool: "RecoveryTool"):
        super().__init__(parent)
        self.setObjectName("recoveryNotice")
        self.setStyleSheet(card_style("recoveryNotice"))
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 8, 8, 8)
        box.setSpacing(2)
        row = QHBoxLayout()
        self.text = QLabel(self)
        self.text.setTextFormat(Qt.PlainText)  # (a file's name is not markup)
        self.restore = QPushButton("Restore", self)
        self.restore.setToolTip("Open this copy; your project's file stays as it is until you save")
        self.restore.clicked.connect(lambda: tool.restore(tool.offered))
        self.close_button = QToolButton(self)
        self.close_button.setText("✕")
        self.close_button.setToolTip(f"Put this away. Nothing is deleted: the copy stays in File → {MENU_TEXT}")
        self.close_button.clicked.connect(tool.dismiss)
        for b in (self.restore, self.close_button):
            b.setFocusPolicy(Qt.NoFocus)  # (the view keeps the keyboard)
        row.addWidget(self.text)
        row.addSpacing(8)
        row.addWidget(self.restore)
        row.addWidget(self.close_button)
        box.addLayout(row)
        self.more = QLabel(self)
        self.more.setObjectName("more")
        box.addWidget(self.more)
        self._fading: QPropertyAnimation | None = None
        parent.installEventFilter(self)
        self.hide()

    def show_for(self, rec: Recovery, others: int):
        name = rec.name if len(rec.name) <= 40 else rec.name[:37] + "…"
        self.text.setText(f"Unsaved work on {name}, {when(rec.saved_at)}")
        self.more.setText(f"{others} more in File → {MENU_TEXT}")
        self.more.setVisible(others > 0)
        self._stop_fading()
        self._place()
        self.show()
        self.raise_()

    def fade(self):
        if self.isHidden() or self._fading is not None:
            return
        effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(effect)
        self._fading = QPropertyAnimation(effect, b"opacity", self)
        self._fading.setDuration(FADE_MS)
        self._fading.setStartValue(1.0)
        self._fading.setEndValue(0.0)
        self._fading.finished.connect(self.put_away)
        self._fading.start()

    def put_away(self):
        self._stop_fading()
        self.hide()

    def _stop_fading(self):
        if self._fading is not None:
            fading, self._fading = self._fading, None
            fading.stop()
            fading.deleteLater()
            self.setGraphicsEffect(None)

    def _place(self):
        self.adjustSize()
        self.move(12, max(self.parentWidget().height() - self.height() - 12, 0))

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Resize and obj is self.parentWidget() and not self.isHidden():
            self._place()
        return False


class RecoveryTool:
    """The notice and the File menu's list (see the module's docstring)."""

    def __init__(self, win):
        self.win = win
        self.notice = RecoveryNotice(win.view, self)
        self.offered: Recovery | None = None  # the copy the notice is about
        file_menu = win.ribbon.file_menu
        self.menu = QMenu(MENU_TEXT, file_menu)
        self.menu.setIcon(icons.icon("undo"))
        file_menu.insertMenu(next(a for a in file_menu.actions() if a.isSeparator()), self.menu)  # (after Save as…)
        file_menu.aboutToShow.connect(self.fill_menu)

    def copies(self) -> list[Recovery]:
        """What can be recovered, newest first (not the copy of the work open here)."""
        return [r for r in find_recoveries() if r.file != self.win.autosaver.file]

    def offer(self) -> bool:
        """At start-up: show the notice for the newest copy not put away before. Whether there was one."""
        recs = self.copies()
        fresh = [r for r in recs if not r.dismissed]
        if not fresh:
            return False
        for r in recs:
            r.mark_offered()
        self.offered = fresh[0]
        self.notice.show_for(fresh[0], len(recs) - 1)
        return True

    def dismiss(self):
        """✕: don't offer this copy again (it stays in the menu)."""
        if self.offered is not None:
            self.offered.mark_offered(dismissed=True)
        self.notice.put_away()
        self.win.statusBar().showMessage(f"Kept in File → {MENU_TEXT} for {KEEP_DAYS} days.", 6000)

    def fill_menu(self):
        self.menu.clear()
        recs = self.copies()
        self.menu.setEnabled(bool(recs))
        self.menu.setToolTip("" if recs else "Nothing to recover")
        for r in recs:
            r.mark_offered()
            name = r.name[:1].upper() + r.name[1:] if r.project is None else r.name
            sub = self.menu.addMenu(f"{name}, {when(r.saved_at)}".replace("&", "&&")
                                    + (" (project saved since)" if r.superseded else ""))
            sub.addAction("Restore").triggered.connect(lambda _=False, r=r: self.restore(r))
            sub.addAction("Delete…").triggered.connect(lambda _=False, r=r: self.delete(r))

    def restore(self, rec: Recovery) -> bool:
        win = self.win
        if not rec.file.exists():
            self._forget(rec)
            win.statusBar().showMessage("That copy is gone: it was recovered or deleted elsewhere.", 8000)
            return False
        if not win._confirm_discard():
            return False
        try:
            doc = rec.document()
        except (ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(win, "Recovery failed", f"The recovery copy can't be read: {e}")
            return False
        win._load(doc, rec.project)
        win.autosaver.adopt(rec)
        win.mark_dirty(True)
        win.autosave()  # (now this rCad's, so another one doesn't offer it)
        self._forget(rec)
        win.statusBar().showMessage(f"Restored unsaved work on {rec.name}: save to keep it.", 10000)
        return True

    def delete(self, rec: Recovery) -> bool:
        if QMessageBox.question(self.win, "Delete recovery copy", f"Delete the unsaved work on {rec.name} from "
                                f"{when(rec.saved_at)}? This can't be undone.") != QMessageBox.Yes:
            return False
        rec.discard()
        self._forget(rec)
        self.win.statusBar().showMessage("Recovery copy deleted.", 4000)
        return True

    def _forget(self, rec: Recovery):
        if self.offered is not None and self.offered.file == rec.file:
            self.offered = None
            self.notice.put_away()
