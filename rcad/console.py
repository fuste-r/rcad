"""🐍 Console: Python typed a line at a time against the model (see scripting.py for the names it
knows), and macros: scripts kept with the project and run from the same window. What a line or a
macro changes in the project is one undo step; one that stops with an error changes nothing.

A macro that came with a project opened from a file (not written in this session) is shown before
it first runs, and runs only when that is agreed: a project from someone else could carry any code."""
from __future__ import annotations

import contextlib
import hashlib
import io
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)

from . import windows
from .scripting import Model

HELLO = ("Python, with the model at hand: add(bd.Box(20, 10, 5), \"Block\"), var(\"width\", 40), steps(), "
         "change(3, value=12), bodies(), mass(), export(\"part.step\"). help(model) says more. "
         "Each line that changes the project is one undo step.")


def _key(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


class ConsoleTool:
    """The console and macros of one main window (`win.console`)."""

    def __init__(self, win):
        self.win = win
        self.model = Model(win)
        self.names = self.model.namespace()
        self.history: list[str] = []  # lines run this session (a new macro starts from them)
        self.trusted: set[str] = set()  # macros' code agreed to run (or written here) this session
        self.dialog: QDialog | None = None
        self.output: QPlainTextEdit | None = None
        self.line: QLineEdit | None = None
        self.macro_pick: QComboBox | None = None
        self._back = 0  # how far up the history Up has gone

    # -- running
    def run(self, code: str, title: str = "") -> tuple[bool, str]:
        """Run Python against the model: (it went through, what it printed, or the error). An
        expression's value is shown as at a Python prompt. A run that fails puts the project back."""
        win = self.win
        win._settle_session()
        before = win.doc.to_dict()
        out = io.StringIO()
        ok = True
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    compiled = compile(code, title or "<console>", "eval")
                except SyntaxError:
                    exec(compile(code, title or "<console>", "exec"), self.names)
                else:
                    value = eval(compiled, self.names)
                    if value is not None:
                        self.names["_"] = value
                        print(repr(value))
        except (Exception, SystemExit):
            ok = False
            lines = traceback.format_exc().splitlines()
            # (from the code typed on: not rCad's own frames above it)
            start = next((k for k, s in enumerate(lines) if (title or "<console>") in s), 1)
            out.write("\n".join(["Traceback (most recent call last):"] + lines[start:]) + "\n")
        after = win.doc.to_dict()
        if after != before:
            if ok:
                win._undo.append(before)
                win._redo.clear()
            else:  # (nothing of a run that failed is kept)
                win._restore_doc(before)
                out.write("Nothing was changed.\n")
            win.rebuild()
            win.refresh_looks()
        return ok, out.getvalue()

    def run_line(self, code: str) -> bool:
        code = code.rstrip()
        if not code.strip():
            return True
        self.history.append(code)
        self._back = 0
        self._say(">>> " + code.replace("\n", "\n... "))
        ok, said = self.run(code)
        if said:
            self._say(said.rstrip("\n"), error=not ok)
        return ok

    # -- macros
    def save_macro(self, name: str, code: str):
        """Keep a macro with the project (a new name, or new code for one it has)."""
        name = name.strip()
        if not name:
            raise ValueError("a macro needs a name")
        self.win.doc.macros[name] = code
        self.trusted.add(_key(code))  # (written here)
        self.win.mark_dirty()
        self._fill_macros(name)

    def remove_macro(self, name: str):
        if self.win.doc.macros.pop(name, None) is not None:
            self.win.mark_dirty()
            self._fill_macros()

    def run_macro(self, name: str) -> bool:
        code = self.win.doc.macros.get(name)
        if code is None:
            self.win.statusBar().showMessage(f"There is no macro {name!r}.", 4000)
            return False
        if _key(code) not in self.trusted:
            if not self.confirm(name, code):
                return False
            self.trusted.add(_key(code))
        self._say(f"▶ {name}")
        ok, said = self.run(code, f"<macro {name}>")
        if said:
            self._say(said.rstrip("\n"), error=not ok)
        self.win.statusBar().showMessage(f"Macro {name} {'ran' if ok else 'stopped with an error (see 🐍 Console)'}.",
                                         5000)
        return ok

    def confirm(self, name: str, code: str) -> bool:
        """Ask before running a macro that came with the project: it can do anything Python can."""
        box = QMessageBox(QMessageBox.Warning, "Run this macro?",
                          f"The macro “{name}” came with this project. A macro is Python: it can do anything "
                          "a program on this computer can, so run it only if you trust where the project "
                          "came from. Its code is under Show Details.",
                          QMessageBox.Yes | QMessageBox.No, self.dialog or self.win)
        box.setDetailedText(code)
        box.setDefaultButton(QMessageBox.No)
        return box.exec() == QMessageBox.Yes

    def forget_trust(self):
        """Another project: its macros are asked about again."""
        self.trusted.clear()

    # -- the window
    def show(self):
        if self.dialog is None:
            self._build()
        self._fill_macros()
        self.dialog.show()
        self.dialog.raise_()
        self.line.setFocus()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Console")
        d.setWindowModality(Qt.NonModal)
        lay = QVBoxLayout(d)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        self.output = QPlainTextEdit(d)
        self.output.setReadOnly(True)
        self.output.setFont(mono)
        self.output.setPlainText(HELLO)
        lay.addWidget(self.output, 1)
        self.line = QLineEdit(d)
        self.line.setFont(mono)
        self.line.setPlaceholderText(">>> Python (Enter runs it; ↑ ↓ go through what was typed)")
        self.line.returnPressed.connect(self._entered)
        QShortcut(QKeySequence(Qt.Key_Up), self.line, lambda: self._recall(1))
        QShortcut(QKeySequence(Qt.Key_Down), self.line, lambda: self._recall(-1))
        lay.addWidget(self.line)
        row = QHBoxLayout()
        row.addWidget(QLabel("Macro", d))
        self.macro_pick = QComboBox(d)
        self.macro_pick.setMinimumWidth(160)
        row.addWidget(self.macro_pick, 1)
        for text, tip, slot in [
                ("▶ Run", "Run the picked macro (one undo step)", lambda: self._run_picked()),
                ("✎ Edit…", "Change the picked macro's code", lambda: self.edit_macro(self.macro_pick.currentText())),
                ("＋ New…", "A new macro, starting from what was typed in the console", lambda: self.edit_macro(None)),
                ("🗑", "Remove the picked macro from the project", lambda: self.remove_macro(self.macro_pick.currentText()))]:
            b = QPushButton(text, d)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        lay.addLayout(row)
        windows.dress(d)
        d.resize(760, 460)
        self.dialog = d

    def _fill_macros(self, pick: str | None = None):
        if self.macro_pick is None:
            return
        current = pick or self.macro_pick.currentText()
        self.macro_pick.clear()
        self.macro_pick.addItems(sorted(self.win.doc.macros))
        k = self.macro_pick.findText(current)
        if k >= 0:
            self.macro_pick.setCurrentIndex(k)

    def _run_picked(self):
        name = self.macro_pick.currentText()
        if name:
            self.run_macro(name)

    def edit_macro(self, name: str | None) -> QDialog:
        """The macro editor: its name and code (a new one starts from the lines typed this session)."""
        code = self.win.doc.macros.get(name, "") if name else "\n".join(self.history)
        d = QDialog(self.dialog or self.win)
        d.setWindowTitle(f"Macro {name}" if name else "New macro")
        lay = QVBoxLayout(d)
        title = QLineEdit(name or "", d)
        title.setPlaceholderText("Its name")
        lay.addWidget(title)
        text = QPlainTextEdit(code, d)
        text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        lay.addWidget(text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel, d)

        def save():
            new = title.text().strip()
            if not new:
                title.setFocus()
                return
            if name and new != name:
                self.win.doc.macros.pop(name, None)
            self.save_macro(new, text.toPlainText())
            d.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(d.reject)
        lay.addWidget(buttons)
        windows.dress(d)
        d.resize(640, 420)
        d.title_edit, d.code_edit, d.save = title, text, save  # (for tests)
        d.show()
        return d

    def _entered(self):
        text = self.line.text()
        self.line.clear()
        self.run_line(text)

    def _recall(self, way: int):
        if not self.history:
            return
        self._back = min(max(self._back + way, 0), len(self.history))
        self.line.setText(self.history[-self._back] if self._back else "")

    def _say(self, text: str, error: bool = False):
        if self.output is None:
            return
        self.output.appendPlainText(text)
        bar = self.output.verticalScrollBar()
        bar.setValue(bar.maximum())

    def text(self) -> str:
        return self.output.toPlainText() if self.output is not None else ""

