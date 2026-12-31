"""Create → Script step: a history step whose shape a Python script makes (see script_step), written in
a window of its own: its name, what it does with the shape (a new body, added, cut), the script, and
the variables it can use. OK runs it (one undo step) and keeps it only if it works; a double-click on
the step in the History opens it again.

A project's script steps aren't run when it is opened until they are agreed to: rCad asks once for
them all, and one left unrun can be read here and run with OK."""
from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QVBoxLayout)

from . import script_step, windows
from .kernel import Feature


class ScriptTool:
    """The script steps of one main window (`win.script_tool`)."""

    def __init__(self, win):
        self.win = win
        self.dialog: QDialog | None = None
        self.index: int | None = None  # the step being edited (None: a new one)
        self.name: QLineEdit | None = None
        self.op: QComboBox | None = None
        self.code: QPlainTextEdit | None = None
        self.note: QLabel | None = None
        self.error: QLabel | None = None

    # -- the window
    def open(self, index: int | None = None) -> QDialog:
        """The script window for a new step, or for step `index`."""
        win = self.win
        win._settle_session()
        if self.dialog is None:
            self._build()
        self.index = index
        f = win.doc.features[index] if index is not None else None
        script = (f.script if f is not None else None) or script_step.new_script()
        self.name.setText(f.name if f is not None else self._new_name())
        self.op.setCurrentIndex(max(0, [k for k, _w in script_step.OPS].index(script.get("op", "new"))))
        self.code.setPlainText(script["code"])
        names = ", ".join(win.doc.variables) or "none yet (Variables makes them)"
        trust = ("" if f is None or script_step.is_trusted(script["code"]) else
                 "<p style='color:#c0392b'><b>This script came with the project and hasn't been run.</b> "
                 "A script can do whatever a program on this computer can: read it, and press OK to run it "
                 "only if you trust where the project came from.</p>")
        self.note.setText(f"{trust}Set <code>result</code> to the shape this step makes. <code>bd</code> is "
                          f"build123d, <code>part</code> the model so far; the variables: {names}. It runs again "
                          f"whenever the model rebuilds, so it follows the variables it names.")
        self.error.setText(win.doc.errors.get(index, "") if index is not None else "")
        self.error.setVisible(bool(self.error.text()))
        self.dialog.setWindowTitle("Edit script step" if f is not None else "Script step")
        self.dialog.show()
        self.dialog.raise_()
        self.code.setFocus()
        return self.dialog

    def _new_name(self) -> str:
        names = {f.name for f in self.win.doc.features}
        k = 1
        while f"Script {k}" in names:
            k += 1
        return f"Script {k}"

    def _build(self):
        d = QDialog(self.win)
        lay = QVBoxLayout(d)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name", d))
        self.name = QLineEdit(d)
        row.addWidget(self.name, 1)
        row.addWidget(QLabel("The shape is", d))
        self.op = QComboBox(d)
        for _k, word in script_step.OPS:
            self.op.addItem(word)
        self.op.setToolTip("New body: kept apart; Add: joined to the bodies it touches; Cut: taken from them")
        row.addWidget(self.op)
        lay.addLayout(row)
        self.note = QLabel(d)
        windows.quiet(self.note)
        lay.addWidget(self.note)
        self.code = QPlainTextEdit(d)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setStyleHint(QFont.Monospace)
        self.code.setFont(font)
        self.code.setTabStopDistance(4 * self.code.fontMetrics().horizontalAdvance(" "))
        self.code.setLineWrapMode(QPlainTextEdit.NoWrap)  # (Python: a line is a line)
        lay.addWidget(self.code, 1)
        self.error = QLabel(d)
        self.error.setWordWrap(True)
        self.error.setProperty("wrong", True)
        lay.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, d)
        buttons.button(QDialogButtonBox.Ok).setToolTip("Run the script and keep the step if it works")
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(d.reject)
        lay.addWidget(buttons)
        windows.dress(d)
        d.resize(640, 460)
        self.dialog = d

    def _ok(self):
        ok, message = self.apply(self.code.toPlainText(), [k for k, _w in script_step.OPS][self.op.currentIndex()],
                                 self.name.text().strip(), self.index)
        if ok:
            self.dialog.accept()
        else:
            self.error.setText(message)
            self.error.show()

    # -- the step
    def apply(self, code: str, op: str = "new", name: str = "", index: int | None = None) -> tuple[bool, str]:
        """Add a script step (or change step `index` to this script) and rebuild: one undo step. A
        script that fails leaves the project as it was: (False, what went wrong)."""
        win = self.win
        if not code.strip():
            return False, "Write the script first."
        script_step.trust(code)  # (written or read here, and run with OK)
        win._push_undo()
        before = win._undo[-1] if win._undo else None
        doc = win.doc
        if index is None:
            index = doc.add(Feature("script", name or self._new_name(), script=script_step.new_script(code, op)))
        else:
            f = doc.features[index]
            f.script = script_step.new_script(code, op)
            f.name = name or f.name
            f.version += 1
        if not win.rebuild():
            return False, "Stopped."
        if index in win.doc.errors:
            message = win.doc.errors[index]
            if before is not None:
                win._undo.pop()
                win._restore_doc(before)
                win.rebuild()
            return False, message
        self.index = index
        return True, ""

    # -- a project's scripts
    def ask_trust(self, doc) -> bool:
        """When a project with script steps is opened: run them? (Asked once for them all; True if
        they may run.) Those not agreed to are left unbuilt, each with a note saying why."""
        codes = [f.script["code"] for f in doc.features if f.kind == "script" and f.script]
        waiting = [c for c in codes if not script_step.is_trusted(c)]
        if not waiting:
            return True
        n = len(codes)
        answer = QMessageBox.question(
            self.win, "Run the project's scripts?",
            f"This project has {n} script step{'s' if n != 1 else ''}: Python that makes shapes as the model "
            "rebuilds. A script can do whatever a program on this computer can, so run them only if you trust "
            "where the project came from.\n\nRun them? (No: they are left unbuilt; double-click one in the "
            "History to read it, and OK runs it.)", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return False
        for c in waiting:
            script_step.trust(c)
        return True
