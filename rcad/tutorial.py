"""A short built-in tutorial: a card over the view walks through a first part (a sized rectangle,
extruded, an edge rounded, a hole cut through it from a sketch on its top, saved). Each step says
what to do and moves on by itself once it is done; Back and Skip move by hand, ✕ stops."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

CHECK_MS = 300  # how often the current step is checked
ADVANCE_MS = 900  # how long "Done" shows before the next step


@dataclass
class Step:
    title: str
    text: str
    done: Callable  # done(window, start) -> bool; `start` is what begin(window) noted when the step began
    begin: Callable = lambda w: None


def _sketch(w):
    return w.sketch if w.mode == "sketch" and 0 <= w.sketch_index < len(w.doc.features) else None


def _sized(w, start) -> bool:
    sk = _sketch(w)
    return sk is not None and sum(c.value is not None and c.kind in ("distance", "spacing")
                                  for c in sk.constraints) >= 2


def _quiet(w) -> bool:
    """No tool settings bar is open (the step was kept with ✓ or Enter)."""
    return w._session is None


def _new_steps(w, start, kind, test=lambda f: True) -> bool:
    return _quiet(w) and any(f.kind == kind and test(f) and i not in w.doc.errors
                             for i, f in enumerate(w.doc.features) if i >= start)


STEPS = [
    Step("Draw a rectangle",
         "You're in a sketch on the XY plane, looking down at it. Press <b>R</b> (or ⬜ Rectangle in "
         "Draw) and click two opposite corners.",
         lambda w, s: (sk := _sketch(w)) is not None and bool(sk.regions())),
    Step("Give it a size",
         "Click the rectangle's bottom line, press <b>D</b>, type <b>40</b> and Enter. Then click a side, "
         "<b>D</b>, <b>30</b>, Enter. Units and maths work too (<code>1.5in</code>, <code>60/2</code>).",
         _sized),
    Step("Leave the sketch",
         "Click <b>✓ Exit sketch</b> on the tool line (or right-click on empty space). The view swings "
         "round so you see it in 3D.",
         lambda w, s: w.mode == "model"),
    Step("Extrude it",
         "Click inside the rectangle: an arrow appears. Drag it up, or type <b>10</b>, then Enter. "
         "(E extrudes too.)",
         lambda w, s: _new_steps(w, s, "extrude") and w.doc.part is not None,
         lambda w: len(w.doc.features)),
    Step("Round an edge",
         "Click one of the top edges, then <b>◐ Fillet</b> in the buttons beside it. Type <b>3</b> and "
         "Enter. Resting on a button first shows what it would do.",
         lambda w, s: _new_steps(w, s, "fillet"),
         lambda w: len(w.doc.features)),
    Step("Sketch on the top",
         "Click the top face, then <b>✏️ Sketch</b> beside it. Press <b>C</b> and click a centre, then "
         "a point on the circle's edge.",
         lambda w, s: (sk := _sketch(w)) is not None and w.sketch_index >= s and bool(sk.circles),
         lambda w: len(w.doc.features)),
    Step("Cut a hole",
         "<b>✓ Exit sketch</b>, click inside the circle and drag the arrow <i>down</i> into the part (in "
         "cuts, out adds). Type <b>-10</b> (down 10 mm) to go right through, then Enter.",
         lambda w, s: _new_steps(w, s, "extrude", lambda f: f.resolved_cut is True),
         lambda w: len(w.doc.features)),
    Step("Save it",
         "Press <b>Ctrl+S</b> and pick a name. Any step can be changed later: double-click it in the "
         "history on the left.",
         lambda w, s: w.path is not None and not w.dirty),
]

DONE_TEXT = ("That's a first part. <b>?</b> or <b>F1</b> lists the keys, and the tool line along the "
             "bottom has every tool.")


class TutorialCard(QFrame):
    """The card over the view. Owner: the main window (its state is checked each CHECK_MS)."""

    def __init__(self, parent: QWidget, owner):
        super().__init__(parent)
        self.owner = owner
        self.setObjectName("tutorialCard")
        self.setStyleSheet(
            "#tutorialCard { background: rgba(28,30,36,235); border: 1px solid rgba(255,255,255,50);"
            "  border-radius: 10px; }"
            "#tutorialCard QLabel { color: #e8e8ec; }"
            "#tutorialCard QLabel#count { color: #9aa0b0; font-size: 11px; }"
            "#tutorialCard QLabel#title { font-weight: bold; font-size: 14px; }"
            "#tutorialCard QLabel#tick { color: #6fdc8c; font-weight: bold; }"
            "#tutorialCard QPushButton { color: #ffffff; background: rgba(255,255,255,30);"
            "  border: 1px solid rgba(255,255,255,60); border-radius: 4px; padding: 3px 10px; }"
            "#tutorialCard QPushButton:hover { background: rgba(70,110,200,230); }"
            "#tutorialCard QToolButton { color: #ffffff; border: none; padding: 0 4px; }")
        self.setFixedWidth(330)
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 10, 12)
        top = QHBoxLayout()
        self.count = QLabel(self)
        self.count.setObjectName("count")
        close = QToolButton(self)
        close.setText("✕")
        close.setToolTip("Stop the tutorial")
        close.clicked.connect(owner.stop_tutorial)
        top.addWidget(self.count)
        top.addStretch(1)
        top.addWidget(close)
        box.addLayout(top)
        self.title = QLabel(self)
        self.title.setObjectName("title")
        box.addWidget(self.title)
        self.text = QLabel(self)
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.RichText)
        box.addWidget(self.text)
        self.tick = QLabel("✓ Done", self)
        self.tick.setObjectName("tick")
        box.addWidget(self.tick)
        row = QHBoxLayout()
        self.back = QPushButton("◀ Back", self)
        self.back.clicked.connect(lambda: owner.tutorial_go(owner.tutorial_step - 1))
        self.next = QPushButton("Skip ▶", self)
        self.next.clicked.connect(lambda: owner.tutorial_go(owner.tutorial_step + 1))
        row.addWidget(self.back)
        row.addStretch(1)
        row.addWidget(self.next)
        box.addLayout(row)
        self.hide()

    def show_step(self, k: int, done: bool):
        if k >= len(STEPS):
            self.count.setText("Tutorial")
            self.title.setText("Well done")
            self.text.setText(DONE_TEXT)
            self.tick.hide()
            self.back.show()
            self.next.setText("Close")
        else:
            s = STEPS[k]
            self.count.setText(f"Tutorial · step {k + 1} of {len(STEPS)}")
            self.title.setText(s.title)
            self.text.setText(s.text)
            self.tick.setVisible(done)
            self.back.setVisible(k > 0)
            self.next.setText("Next ▶" if done else "Skip ▶")
        self.adjustSize()
        self.move(12, 12)
        self.show()
        self.raise_()


class TutorialMixin:
    """Mixed into MainWindow."""

    def _init_tutorial(self):
        self.tutorial_step = -1  # -1: not running
        self._tutorial_start = None
        self._tutorial_done = False
        self.tutorial_card = TutorialCard(self.view, self)
        self._tutorial_timer = QTimer(self)
        self._tutorial_timer.setInterval(CHECK_MS)
        self._tutorial_timer.timeout.connect(self.check_tutorial)
        self._tutorial_advance = QTimer(self)
        self._tutorial_advance.setSingleShot(True)
        self._tutorial_advance.setInterval(ADVANCE_MS)
        self._tutorial_advance.timeout.connect(lambda: self.tutorial_go(self.tutorial_step + 1))

    @property
    def tutorial_running(self) -> bool:
        return self.tutorial_step >= 0

    def start_tutorial(self) -> bool:
        """Start over in a new project (asking first if there are unsaved changes)."""
        if not self._confirm_discard():
            return False
        self.dirty = False  # (already asked)
        self.file_new()
        self.tutorial_go(0)
        self._tutorial_timer.start()
        return True

    def stop_tutorial(self):
        self.tutorial_step = -1
        self._tutorial_timer.stop()
        self._tutorial_advance.stop()
        self.tutorial_card.hide()
        self.view.setFocus()

    def tutorial_go(self, k: int):
        if k >= len(STEPS) + 1 or k < 0:
            self.stop_tutorial()
            return
        self._tutorial_advance.stop()
        self.tutorial_step = k
        self._tutorial_done = False
        self._tutorial_start = STEPS[k].begin(self) if k < len(STEPS) else None
        self.tutorial_card.show_step(k, False)
        self.view.setFocus()
        self.check_tutorial()

    def check_tutorial(self) -> bool:
        """Is the current step done? (It then shows ✓ and moves on shortly.)"""
        k = self.tutorial_step
        if not 0 <= k < len(STEPS) or self._tutorial_done:
            return self._tutorial_done
        try:
            done = bool(STEPS[k].done(self, self._tutorial_start))
        except Exception:
            done = False
        if done:
            self._tutorial_done = True
            self.tutorial_card.show_step(k, True)
            self._tutorial_advance.start()
        return done
