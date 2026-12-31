"""Asking for what a tool needs. A tool started without the right selection says what to click on a card at
the bottom of the view and waits: only what it can use is picked, a click adds to what is picked when it
takes several (no Ctrl needed), and it starts by itself once it has what it needs, or with Continue (Enter)
when more could be added. Esc, a right-click or another tool ends the asking.

The same card says why a tool can't do anything yet (`say`), with a button for what to do first."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QWidget

from . import icons, motion
from .style import card

READY, GO = "ready", "go"  # enough to go on with, but more could be added; all there is to pick
SAY_MS = 7000  # how long a notice stays
WIDEST = 860  # px: a longer text goes on more lines
MOST_LINES = 7
WRONG = "#ff8078"  # (as an error reads on the other cards)


@dataclass(frozen=True)
class Want:
    """What a tool needs: the kinds that can be picked ("face", "edge", "corner", "plane", or "body": a click
    on any of its faces), whether it takes several, and `enough(win)` → None, READY or GO."""
    kinds: tuple[str, ...]
    enough: Callable[[object], str | None]
    several: bool = False


# -- what is selected
def faces(win) -> list[int]:
    m = win.doc.mesh
    return sorted(k for k in win.view.sel_faces if m is not None and 0 <= k < len(m._face_shapes))


def edges(win) -> list[int]:
    m = win.doc.mesh
    return sorted(k for k in win.view.sel_edges if m is not None and 0 <= k < len(m._edge_shapes))


def face_kinds(win) -> list[str]:
    return [win.doc.mesh._face_shapes[k].geom_type.name for k in faces(win)]


# -- the usual needs
def _one_face(*kinds):
    def enough(win):
        got = face_kinds(win)
        return GO if len(got) == 1 and (not kinds or got[0] in kinds) else None
    return enough


ONE_FACE = Want(("face",), _one_face())
FLAT_FACE = Want(("face",), _one_face("PLANE"))
FLAT_OR_ROUND = Want(("face",), _one_face("PLANE", "CYLINDER"))
FACES = Want(("face",), lambda win: READY if faces(win) else None, several=True)
EDGES = Want(("edge",), lambda win: READY if edges(win) else None, several=True)
FACE_OR_RIM = Want(("face", "edge"), lambda win: GO if faces(win) or edges(win) else None)
ROUND = Want(("face", "edge"), lambda win: GO if face_kinds(win) == ["CYLINDER"] or not faces(win) and [
    win.doc.mesh._edge_shapes[k].geom_type.name for k in edges(win)] == ["CIRCLE"] else None)
BODY = Want(("body",), lambda win: GO if len(win._selected_bodies() or []) == 1 else None)
BODIES = Want(("body",), lambda win: READY if win._selected_bodies() else None, several=True)
TWO_BODIES = Want(("body",), lambda win: READY if len(win._selected_bodies() or []) > 1 else None, several=True)
MATES = Want(("face", "edge"), lambda win: GO if win.mate_kind() else None, several=True)
CONSTRUCTION_PLANE = Want(("plane",), lambda win: GO if win.plane_step(win.view.sel_plane) is not None else None)
ANYTHING = Want(("face", "edge", "corner", "plane"), lambda win: READY if faces(win) or edges(win) or win.view.sel_verts
                or win.view.sel_plane is not None else None, several=True)


class PickCard(QFrame):
    """The card, and the asking. Owner: the main window (win.picks)."""

    def __init__(self, win):
        super().__init__(win.view)
        self.win = win
        self.want: Want | None = None  # while a tool waits for its picks
        self.again: Callable[[], object] | None = None  # starts that tool again
        self._do: Callable[[], object] | None = None  # a notice's button
        self._seen = None
        self.setObjectName("pickCard")
        self.setStyleSheet(card("pickCard"))
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 8, 8, 8)
        row.setSpacing(10)
        self.sign = QLabel(self)  # a warning triangle, when something went wrong
        self.sign.setPixmap(icons.icon("warning", WRONG, WRONG).pixmap(18, 18))
        self.sign.hide()
        self.title = QLabel(self)
        self.title.setObjectName("title")
        self.text = QLabel(self)
        self.text.setTextFormat(Qt.PlainText)
        self.button = QPushButton(self)
        self.button.setObjectName("primary")
        self.button.clicked.connect(self.go)
        self.close_button = QToolButton(self)
        self.close_button.setIcon(icons.icon("cancel", "#ffffff", "#ffffff"))
        self.close_button.setToolTip("Never mind (Esc)")
        self.close_button.clicked.connect(self.close_card)
        for w in (self.sign, self.title, self.text, self.button, self.close_button):
            row.addWidget(w)
        for b in (self.button, self.close_button):
            b.setFocusPolicy(Qt.NoFocus)  # (the view keeps the keyboard)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.close_card)
        win.view.installEventFilter(self)
        self.hide()

    @property
    def asking(self) -> bool:
        return self.want is not None

    @property
    def several(self) -> bool:
        """Whether a click adds to what is picked."""
        return self.want is not None and self.want.several

    def takes(self, kind: str) -> bool:
        """Whether a click can pick this kind of thing now (anything, unless a tool asks for some)."""
        return self.want is None or kind in self.want.kinds

    # -- showing it
    def ask(self, tool: str, text: str, want: Want, again: Callable[[], object]) -> None:
        """`tool` needs something picked first: say what, and call `again` once it is."""
        win, v = self.win, self.win.view
        if win.doc.mesh is None or not win.doc.mesh.faces:
            if want.kinds != ("plane",) and want is not ANYTHING:
                self.say(tool, "There is no part to use it on yet: draw a shape and extrude it first.",
                         "Sketch", win.shortcut_sketch)
                return
        win._settle_session()
        self._timer.stop()
        self.sign.hide()
        self.want, self.again, self._do = want, again, None
        # what can't be used here is no longer picked
        kinds = want.kinds
        if "body" in kinds:
            if not win._selected_bodies():
                v.sel_faces.clear()
        elif "face" not in kinds:
            v.sel_faces.clear()
        if "edge" not in kinds:
            v.sel_edges.clear()
        if "corner" not in kinds:
            v.sel_verts.clear()
        if "plane" not in kinds:
            v.sel_plane = None
        self._seen = self._picked()
        self.title.setText(tool)
        self.text.setText(text)
        self._show()
        v.setFocus()
        win.selector._update_regions()

    def say(self, tool: str, text: str, button: str = "", do: Callable[[], object] | None = None,
            stay: bool = False) -> None:
        """Say why `tool` can't be used now; `button` does what is needed first. It goes away by itself,
        unless it is to `stay` until it is closed or something else starts."""
        self.want = self.again = None
        self._do = do
        self.sign.hide()
        self.title.setText(tool)
        self.text.setText(text)
        self.button.setText(button)
        self._show()
        self._timer.stop()
        if not stay:
            self._timer.start(SAY_MS)
        self.win.selector._refresh_quick()

    def tell(self, title: str, text: str, wrong: bool = True) -> None:
        """Say what went wrong (or, with wrong=False, what was found), instead of a message box: the work can
        go on. It stays until it is closed, or the next change to the model."""
        lines = text.strip().splitlines() or [""]
        if len(lines) > MOST_LINES:
            lines[MOST_LINES - 1:] = [f"… and {len(lines) - MOST_LINES + 1} more"]
        if lines[0].partition(" ")[0].isalpha():  # (not a file's name)
            lines[0] = lines[0][:1].upper() + lines[0][1:]
        self.say(title, "\n".join(lines), stay=True)
        self.sign.setVisible(wrong)
        self._place()

    def let_go(self):
        """Something is being changed: what was told is over."""
        if not self.asking:
            self.close_card()

    def _show(self):
        self._sync_button()
        new = self.isHidden()
        self.show()
        self.raise_()
        self._place()
        if new:
            motion.rise(self)

    def close_card(self):
        was, self.want, self.again, self._do = self.asking, None, None, None
        self._timer.stop()
        self.hide()
        if was:
            self.win.selector._refresh_quick()

    # -- picking
    def _picked(self):
        v = self.win.view
        return frozenset(v.sel_faces), frozenset(v.sel_edges), frozenset(v.sel_verts), v.sel_plane

    def selection_changed(self):
        """Called whenever the selection may have changed: start the tool if it has all it needs."""
        if not self.asking or self._picked() == self._seen:
            return
        self._seen = self._picked()
        if self.want.enough(self.win) == GO:
            self.go()
            return
        self._sync_button()
        self._place()

    def _sync_button(self):
        if self.asking:
            ready = self.want.enough(self.win) is not None
            self.button.setVisible(self.want.several)
            self.button.setEnabled(ready)
            self.button.setText(f"Continue · {self.win.selector._selection_text().lower()}" if ready else "Continue")
            self.button.setToolTip("Go on with what is picked (Enter)")
        else:
            self.button.setVisible(self._do is not None)
            self.button.setEnabled(True)
            self.button.setToolTip("")

    def go(self) -> bool:
        """Continue (Enter): start the tool on what is picked, or do what the notice offers."""
        if self.asking:
            if self.want.enough(self.win) is None:
                return False
            run = self.again
        else:
            run = self._do
        if run is None:
            return False
        self.close_card()
        run()
        return True

    # -- its place
    def _place(self):
        p = self.parentWidget()
        motion.settle(self)
        self.text.setWordWrap(False)
        self.text.setMinimumWidth(0)
        self.adjustSize()
        most = min(p.width() - 24, WIDEST)
        if self.width() > most:  # (a narrow window, or a long text: on more lines)
            self.text.setWordWrap(True)
            rest = self.width() - self.text.width()
            self.text.setMinimumWidth(max(most - rest, 120))
            self.resize(min(self.width(), most), self.sizeHint().height())
            self.setFixedHeight(self.layout().heightForWidth(self.width()))
        else:
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
            self.adjustSize()
        self.move(max((p.width() - self.width()) // 2, 0), max(p.height() - self.height() - 14, 0))

    def eventFilter(self, obj: QWidget, event: QEvent) -> bool:
        if event.type() == QEvent.Resize and not self.isHidden():
            self._place()
        return False
