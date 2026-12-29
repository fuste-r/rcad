"""File → Report a bug, and the small notice in the corner of the view when something went wrong.

The report is put together here for its writer to read and change: what they did, and the version, system,
graphics card and recent errors (see errors). rCad sends nothing: "Open on GitHub" opens a filled-in issue
in the browser, to be sent (or not) there.

An object of its own (MainWindow.bugs) that reaches the window through `win`."""
from __future__ import annotations

import os
import platform
import sys
import time
from collections import Counter
from urllib.parse import quote

from PySide6.QtCore import QEvent, QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QToolButton,
                               QVBoxLayout)

from . import errors
from .about import SOURCE, version
from .recovery_notice import card_style

NEW_ISSUE = SOURCE + "/issues/new"
TEMPLATE = "bug_report.yml"  # in .github/ISSUE_TEMPLATE; the names below are its fields' ids
MAX_URL = 7000  # characters: GitHub refuses a link of much more than 8000
RECENT_DAYS = 7
SHOWN = 3  # errors in a report
KINDS = {"error": "Error", "crash": "Crash", "rebuild": "Rebuild process failed"}


def _commit() -> str:
    """The commit a source copy is at, or ""."""
    git = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".git")
    try:
        with open(os.path.join(git, "HEAD"), encoding="utf-8") as fh:
            head = fh.read().strip()
        if head.startswith("ref: "):
            with open(os.path.join(git, *head[5:].split("/")), encoding="utf-8") as fh:
                head = fh.read().strip()
        return head[:9]
    except OSError:
        return ""


def _library(name: str) -> str:
    try:
        from importlib.metadata import version as v
        return v(name)
    except Exception:
        return getattr(sys.modules.get(name), "__version__", "?")


def _graphics(view) -> str:
    """The graphics card and its driver, as OpenGL names them."""
    if view is None or view.context() is None or not view.context().isValid():
        return "no OpenGL yet"
    from OpenGL import GL
    view.makeCurrent()
    try:
        return ", ".join((GL.glGetString(k) or b"?").decode(errors="replace") for k in (GL.GL_RENDERER, GL.GL_VERSION))
    finally:
        view.doneCurrent()


def _system() -> str:
    try:
        name = platform.freedesktop_os_release()["PRETTY_NAME"] + ", "
    except (OSError, KeyError, AttributeError):
        name = ""
    return name + platform.platform()


def _names(win) -> list[str]:
    """The names of the user's files here, to leave out."""
    if win is None:
        return []
    found = [f.imported.get("name") for f in win.doc.features if f.imported]
    if win.path:
        base = os.path.basename(win.path)
        found += [win.path, base] + ([os.path.splitext(base)[0]] if len(base) > 8 else [])
    return [n for n in found if isinstance(n, str) and len(n) > 2]


def _model(win) -> str:
    """What is open, in numbers only."""
    doc = win.doc
    kinds = ", ".join(f"{n} {k}" for k, n in Counter(f.kind for f in doc.features).items()) or "empty"
    faces = f"; {len(doc.mesh.faces)} faces" if doc.mesh is not None else ""
    doing = f"in a sketch, tool {win.tool}" if win.mode == "sketch" else "in the model"
    return f"{kinds}{faces}; {doing}"


def details(win=None, first: dict | None = None) -> str:
    """The technical part of the report. first: the error it is about."""
    commit = "" if getattr(sys, "frozen", False) else _commit()
    how = "installed build" if getattr(sys, "frozen", False) else f"from source{' at ' + commit if commit else ''}"
    rows = [("rCad", lambda: f"{version()}, {how}"),
            ("System", _system),
            ("Display", lambda: f"{QGuiApplication.platformName()}, scale {QGuiApplication.primaryScreen().devicePixelRatio():g}"),
            ("Graphics", lambda: _graphics(win.view if win is not None else None)),
            ("Libraries", lambda: f"Python {platform.python_version()}, " + ", ".join(
                f"{n} {_library(n)}" for n in ("PySide6", "build123d", "cadquery-ocp-novtk", "numpy")))]
    if win is not None:
        rows.append(("Model", lambda: _model(win)))
    lines = []
    for name, get in rows:
        try:
            lines.append(f"{name}: {get()}")
        except Exception as e:  # (a report must come up whatever is broken)
            lines.append(f"{name}: unknown ({type(e).__name__})")
    if win is not None and win.doc.errors:
        lines += ["", "Steps that fail now:"]
        lines += [f"- {win.doc.features[i].kind}: {why}" for i, why in sorted(win.doc.errors.items())
                  if i < len(win.doc.features)]
    since = time.time() - RECENT_DAYS * 86400
    recent = [e for e in reversed(errors.entries()) if e["time"] >= since and e != first]
    for e in ([first] if first else []) + recent[:SHOWN - bool(first)]:
        n = errors.times(e)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(e["time"]))
        lines += ["", f"{KINDS.get(e.get('kind'), 'Error')}, {when}{f', {n} times' if n > 1 else ''}"
                      f"{', rCad ' + e['version'] if e.get('version') not in ('', None, version()) else ''}:", e["text"]]
    return errors.scrub("\n".join(lines), _names(win))


def issue_url(title: str, happened: str, info: str) -> tuple[str, bool]:
    """The link to a filled-in new issue: (link, whether everything fitted)."""
    def link(happened, info):
        fields = {"template": TEMPLATE, "title": title, "happened": happened, "details": info}
        return NEW_ISSUE + "?" + "&".join(f"{k}={quote(v, safe='')}" for k, v in fields.items() if v)

    title = title[:200]
    url = link(happened, info)
    if len(url) <= MAX_URL:
        return url, True
    note = "\n[…] (shortened: paste the whole report here)"

    def longest(text, make):  # as much of the text as fits
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if len(make(text[:mid] + note)) <= MAX_URL else (lo, mid - 1)
        return text[:lo] + note

    if len(link(happened, note)) > MAX_URL:
        happened, info = longest(happened, lambda t: link(t, note)), note
    else:
        info = longest(info, lambda t: link(happened, t))
    return link(happened, info), False


class BugReport(QDialog):
    """The report, to read, change, and copy or take to GitHub."""

    def __init__(self, win=None, entry: dict | None = None):
        super().__init__(win)
        self.setWindowTitle("Report a bug")
        lay = QVBoxLayout(self)
        intro = QLabel("rCad sends nothing by itself. <b>Open on GitHub</b> opens this report in your browser, where "
                       "you can read it again before you submit it (it needs a GitHub account, and issues there are "
                       "public).", self)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.title = QLineEdit(self)
        self.title.setPlaceholderText("In a few words: what is wrong")
        lay.addWidget(self.title)
        lay.addWidget(QLabel("What did you do, what happened, and what did you expect?", self))
        self.happened = QPlainTextEdit(self)
        self.happened.setTabChangesFocus(True)
        self.happened.setPlaceholderText("1. I drew a rectangle…\n2. I clicked…\n\nIt … but I expected …")
        lay.addWidget(self.happened, 2)
        lay.addWidget(QLabel("Details that help find it (change or delete anything you'd rather not share):", self))
        self.details = QPlainTextEdit(details(win, entry), self)
        self.details.setTabChangesFocus(True)
        self.details.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.details.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        lay.addWidget(self.details, 3)
        note = QLabel("Folders and file names are left out. Your project isn't included: if it helps to show the bug and "
                      "you're happy for anyone to see it, attach it to the issue yourself (zipped: GitHub doesn't take "
                      ".rcad files as they are).", self)
        note.setWordWrap(True)
        lay.addWidget(note)
        self.said = QLabel("", self)
        self.said.setWordWrap(True)
        self.said.hide()
        lay.addWidget(self.said)
        row = QHBoxLayout()
        self.buttons = {}
        for text, slot, tip in [("Open log folder", self.open_log, "Where rCad keeps its errors on this computer"),
                                (None, None, None),
                                ("Copy report", self.copy, "Copy all of it, to send some other way"),
                                ("Open on GitHub", self.open_issue, NEW_ISSUE),
                                ("Close", self.close, "")]:
            if text is None:
                row.addStretch(1)
                continue
            b = self.buttons[text] = QPushButton(text, self)
            b.setAutoDefault(False)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, slot=slot: slot())
            row.addWidget(b)
        lay.addLayout(row)
        self.resize(680, 620)
        self.title.setFocus()

    def text(self) -> str:
        return (f"{self.title.text().strip() or 'Bug report'}\n\n{self.happened.toPlainText().strip()}\n\n"
                f"```\n{self.details.toPlainText().strip()}\n```\n")

    def say(self, text: str):
        self.said.setText(text)
        self.said.show()

    def copy(self):
        QGuiApplication.clipboard().setText(self.text())
        self.say("Copied.")

    def open_issue(self):
        url, whole = issue_url(self.title.text().strip(), self.happened.toPlainText().strip(),
                               self.details.toPlainText().strip())
        if not whole:
            QGuiApplication.clipboard().setText(self.text())
        if not QDesktopServices.openUrl(QUrl.fromEncoded(url.encode())):
            QGuiApplication.clipboard().setText(self.text())
            self.say(f"The browser didn't open. The report is copied: paste it in a new issue at {NEW_ISSUE}")
        elif whole:
            self.say("Opened in your browser: it is sent when you submit it there.")
        else:
            self.say("Opened in your browser, shortened, as it is too long for a link. The whole report is copied: "
                     "paste it over the shortened part.")

    def open_log(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(errors.folder())))


class BugNotice(QFrame):
    """The card in the view's bottom left corner (above the recovery one). It never takes the keyboard."""

    def __init__(self, parent, tool: "BugTool"):
        super().__init__(parent)
        self.setObjectName("bugNotice")
        self.setStyleSheet(card_style("bugNotice"))
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 8, 8, 8)
        box.setSpacing(2)
        row = QHBoxLayout()
        self.text = QLabel(self)
        self.report = QPushButton("Report…", self)
        self.report.setToolTip("See what went wrong, and report it if you like. Nothing is sent by itself")
        self.report.clicked.connect(lambda: tool.open(tool.entry))
        self.close_button = QToolButton(self)
        self.close_button.setText("✕")
        self.close_button.setToolTip("Put this away (it stays in the log: File → Report a bug…)")
        self.close_button.clicked.connect(self.hide)
        for b in (self.report, self.close_button):
            b.setFocusPolicy(Qt.NoFocus)
        row.addWidget(self.text)
        row.addSpacing(8)
        row.addWidget(self.report)
        row.addWidget(self.close_button)
        box.addLayout(row)
        self.more = QLabel(self)
        self.more.setObjectName("more")
        box.addWidget(self.more)
        self.below = tool.win.recovery.notice
        parent.installEventFilter(self)
        self.below.installEventFilter(self)
        self.hide()

    def show_for(self, entry: dict):
        crash = entry["kind"] == "crash"
        self.text.setText("rCad closed unexpectedly last time" if crash else "Something went wrong in rCad")
        self.more.setText("Reporting it helps to get it fixed" if crash else "Your project is still open; check the last thing you did")
        self.show()
        self._place()
        self.raise_()

    def _place(self):
        self.adjustSize()
        under = 0 if self.below.isHidden() else self.below.height() + 8
        self.move(12, max(self.parentWidget().height() - self.height() - 12 - under, 0))

    def eventFilter(self, obj, event) -> bool:
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.Hide) and not self.isHidden():
            self._place()
        return False


class BugTool(QObject):
    """The notice and the report window (see the module's docstring)."""
    happened = Signal(object)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.notice = BugNotice(win.view, self)
        self.entry: dict | None = None  # what the notice is about
        self.dialog: BugReport | None = None
        # (queued: an error can come from another thread, or from the middle of drawing)
        self.happened.connect(self.show_notice, Qt.QueuedConnection)
        errors.listener = self.happened.emit

    def show_notice(self, entry: dict | None):
        if entry is not None:
            self.entry = entry
            self.notice.show_for(entry)

    def open(self, entry: dict | None = None) -> BugReport:
        self.notice.hide()
        if self.dialog is not None and self.dialog.isVisible():  # (keep what is being written)
            if entry is not None and entry["text"] not in self.dialog.details.toPlainText():
                self.dialog.details.appendPlainText(f"\n{errors.scrub(entry['text'], _names(self.win))}")
        else:
            if self.dialog is not None:
                self.dialog.deleteLater()
            self.dialog = BugReport(self.win, entry)
            self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        return self.dialog


def cant_start():
    """rCad's window couldn't be made (the error is in the log): show the report instead of nothing."""
    d = BugReport(None, next(iter(errors.entries()[-1:]), None))
    d.setWindowTitle("rCad couldn't start")
    d.exec()
