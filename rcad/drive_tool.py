"""▶ Drive: move a joint through its range with a slider in the settings bar, watching which bodies
overlap as it goes; ▶ Play moves it to and fro on its own, and ⟳ Sweep goes through the whole range
and lists where bodies overlap. ✓ keeps where it was left (one undo step), ✕ puts it back. The
joint driven is the selected body's (or else the last one that turns or slides). See drive.py."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

from . import drive
from .kernel import JOINTS, interference
from .tool_bar import Button, Choice, Number, set_button_text

PLAY_MS = 40  # between frames while playing
PLAY_FRAMES = 60  # frames from one end to the other


class DriveTool:
    """The ▶ Drive tool of one main window (`win.drive_tool`)."""

    def __init__(self, win):
        self.win = win
        self.index: int | None = None  # the joint step being driven
        self.check = "on"  # overlaps checked at each position ("on" / "off"), remembered between uses
        self.overlaps: list = []  # [(body, body, mm³)] where it is now (when checked)
        self.report: list[str] = []  # what the last sweep found
        self.timer = QTimer(win)
        self.timer.setInterval(PLAY_MS)
        self.timer.timeout.connect(self._tick)
        self._way = 1.0
        self._busy = False
        self._session = None
        self._watching = False  # (the settings bar closing stops playing)

    # -- starting
    def start(self, i: int | None = None) -> bool:
        win = self.win
        win._settle_session()
        doc = win.doc
        if i is None:
            bodies = win._selected_bodies() or []
            i = drive.joint_for(doc, bodies[0] if len(bodies) == 1 else None)
        if i is None or i not in drive.movable_joints(doc):
            win.statusBar().showMessage("No joint turns or slides yet: ⚙ Joint makes a hinge or a slider.", 6000)
            return False
        f = doc.features[i]
        self.index, self.report, self.overlaps = i, [], []
        items = []
        for dof in drive.dofs(f):
            lo, hi = drive.joint_range(doc, i, dof)
            items.append(Number(dof, "Turn" if dof == "turn" else "Slide", getattr(f, drive.ATTR[dof]),
                                "angle" if dof == "turn" else "length", lo=lo, hi=hi, slider=True))
        items += [Choice("check", "Overlaps", [("on", "Checked"), ("off", "Not checked")], self.check),
                  Button("play", "▶ Play", self.toggle_play, "Move it from one end of its range to the other and "
                         "back, again and again (⏸ stops)"),
                  Button("sweep", "⟳ Sweep", self.run_sweep, "Go through its whole range and list where bodies "
                         "overlap")]

        def apply(f, v):
            for dof in drive.dofs(f):
                if dof in v:
                    setattr(f, drive.ATTR[dof], float(v[dof]))
            self.check = v.get("check", self.check)
            QTimer.singleShot(0, self._check_now)  # (once the model is rebuilt)

        def done(_f):
            self.stop()

        name = f.name or JOINTS.get((f.joint or {}).get("type"), "joint").lower()
        if not self._watching:
            win.tool_bar.active_changed.connect(lambda on: None if on else self.stop())
            self._watching = True
        win._begin_session(f"Drive {name}", items, f, False, apply, done)
        self._session = win._session
        win.statusBar().showMessage("Drag the slider (or type a value) to move the joint; ✓ keeps it there, "
                                    "✕ puts it back.", 6000)
        return True

    def active(self) -> bool:
        return self._session is not None and self.win._session is self._session

    # -- overlaps where it is now
    def _check_now(self):
        if not self.active():
            return
        win = self.win
        if self.check != "on" or self.index in win.doc.errors:
            self.overlaps = []
            return
        self.overlaps = interference(win.doc.part)
        if self.timer.isActive():
            return  # (said when playing stops)
        win.statusBar().showMessage(self._overlap_words() or "No bodies overlap here.", 6000)

    def _overlap_words(self) -> str:
        if not self.overlaps:
            return ""
        names = dict(self.win.body_names())
        inch = getattr(self.win.unit, "name", "mm") == "in"
        return "⚠ " + "; ".join(f"{names.get(str(a), a)} and {names.get(str(b), b)} overlap "
                                + (f"({v / 25.4 ** 3:.4g} in³)" if inch else f"({v:.4g} mm³)")
                                for a, b, v in self.overlaps)

    # -- playing
    def toggle_play(self):
        if self.timer.isActive():
            self.stop()
        elif self.active():
            self._way = 1.0
            self.timer.start()
            b = self.win.tool_bar.buttons.get("play")
            if b is not None:
                set_button_text(b, "⏸ Stop")

    def stop(self):
        was = self.timer.isActive()
        self.timer.stop()
        b = self.win.tool_bar.buttons.get("play")
        if b is not None:
            set_button_text(b, "▶ Play")
        if was and self.active():
            self._check_now()

    def _tick(self):
        """One frame: the first way it moves goes on a step, turning back at the ends."""
        if not self.active():
            self.stop()
            return
        if self._busy:
            return
        win = self.win
        f = win.doc.features[self.index]
        dof = drive.dofs(f)[0]
        lo, hi = drive.joint_range(win.doc, self.index, dof)
        v = getattr(f, drive.ATTR[dof]) + self._way * (hi - lo) / PLAY_FRAMES
        if v >= hi or v <= lo:
            v = min(max(v, lo), hi)
            self._way = -self._way
        self._busy = True
        try:
            win.tool_bar.set_values({dof: v})
        finally:
            self._busy = False

    # -- the whole range
    def run_sweep(self) -> list[str]:
        """Go through the range of each way the joint moves, then say where bodies overlap."""
        if not self.active():
            return []
        self.stop()
        win = self.win
        doc, i = win.doc, self.index
        f = doc.features[i]
        names = {int(k): n for k, n in win.body_names()}
        unit = getattr(win.unit, "name", "mm")
        lines = []
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            for dof in drive.dofs(f):
                lo, hi = drive.joint_range(doc, i, dof)
                found = drive.overlap_report(drive.sweep(doc, i, dof, drive.positions(lo, hi)), names, dof, unit)
                where = f"{lo:g}° to {hi:g}°" if dof == "turn" else (f"{lo / 25.4:.4g} to {hi / 25.4:.4g} in"
                                                                     if unit == "in" else f"{lo:g} to {hi:g} mm")
                head = f"{'Turning' if dof == 'turn' else 'Sliding'} {where}"
                lines += [f"{head}: no bodies overlap."] if not found else [f"{head}:"] + [f"  {s}" for s in found]
        finally:
            QApplication.restoreOverrideCursor()
        win.rebuild()  # (the joint is back where it was: show it there)
        self.report = lines
        win.picks.tell("Sweep", "\n".join(lines), wrong=any(s.startswith("  ") for s in lines))
        return lines
