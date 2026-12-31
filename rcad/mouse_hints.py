"""What the mouse does now, at the right of the status bar: "Click pick the face · Drag turn the view". It
follows what is under the pointer, the tool in use and how far along it is, and the keys held down. Messages
keep the left side: when there isn't room for both, the least needed hints go first."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

from . import navigation, style

WAIT = 40  # ms: many moves of the pointer are one look
GAP = 18  # px between hints
BUTTONS = {Qt.LeftButton: "left", Qt.MiddleButton: "middle", Qt.RightButton: "right"}

# sketch tools that take one kind of click, whatever came before: [(gesture, what it does), ...]
ONE_CLICK = {
    "trim": [("Click", "cut the piece away"), ("Drag", "cut every piece crossed")],
    "split": [("Click", "split the curve there")],
    "fillet": [("Click", "round a corner of two lines")],
    "chamfer": [("Click", "bevel a corner of two lines")],
    "project": [("Click", "bring in an edge, or all of a face's")],
    "text": [("Click", "place the text")],
    "freehand": [("Drag", "draw; it becomes lines and curves")],
}
# the others: what the first click does, then the next
FIRST = {"line": "start the line", "rect": "place a corner", "circle": "place the centre", "arc": "place the centre",
         "tarc": "start on the end of a line or arc", "ellipse": "place the centre", "polygon": "place the centre",
         "spline": "place the first point"}
NEXT = {"line": "end it and start the next", "rect": "place the opposite corner", "circle": "set the size", "arc": "place the start",
        "tarc": "end the arc", "ellipse": "end the first axis", "polygon": "place a corner", "spline": "place the next point"}


def drag_for(preset: str, what: str) -> str:
    """The drag that does `what` ("orbit", "pan") with a navigation preset, in words: "Shift+middle-drag"."""
    p = navigation.PRESETS.get(preset, navigation.PRESETS[navigation.DEFAULT])
    for buttons, mod, does in p.rules:
        if does == what:
            keys = [mod] if mod else []
            return "+".join(keys + [BUTTONS[b] for b in buttons]).capitalize() + "-drag"
    return ""


def hints(win, mods=Qt.NoModifier) -> list[tuple[str, str]]:
    """[(gesture, what it does), ...] as things stand, the most useful first."""
    v = win.view
    if win._busy:
        return []
    if v._typed_live():
        return [("Enter", "use this size"), ("Esc", "undo it")]
    if v._extrude_state is not None and v._dragged or v._fillet_state is not None and v._dragged:
        return [("Let go", "keep this size"), ("Type", "an exact size"), ("Esc", "undo it")]
    if v._press is not None and v._dragged:
        return []  # (turning the view, say: it shows what it does)
    return _in_sketch(win, mods) if win.mode == "sketch" else _on_model(win, mods)


def _view(win, sketching: bool) -> list[tuple[str, str]]:
    nav = navigation.PRESETS.get(win.view.nav.preset, navigation.PRESETS[navigation.DEFAULT])
    turn = "Drag" if nav.left_orbits and not sketching else drag_for(win.view.nav.preset, "orbit")
    return [(turn, "turn the view"), (drag_for(win.view.nav.preset, "pan"), "slide it"), ("Wheel", "zoom")]


def _on_model(win, mods) -> list[tuple[str, str]]:
    v, ask, ctrl = win.view, win.picks, bool(mods & Qt.ControlModifier)
    look = _view(win, False)
    if mods & Qt.AltModifier:
        return [("Alt+drag", "turn the view")]
    if win._session is not None:
        out = []
        if win._session.get("pick") is not None and (win.tool_bar.values() or {}).get("scope") == "picked":
            out = [("Click", "add or leave out a body")]
        return out + [("Enter", "keep it"), ("Right-click", "cancel")] + look
    under = (("corner", "corner") if v.hover_vertex is not None else ("edge", "edge") if v.hover_edge is not None
             else ("region", "area") if win.hover_region is not None else ("face", "face") if v.hover_face is not None
             else ("plane", "plane") if v.hover_plane is not None else None)
    if ask.asking:
        kinds = [{"corner": "corner"}.get(k, k) for k in ask.want.kinds]
        what = "body" if "body" in kinds else under[1] if under else " or ".join(kinds)
        return [("Click", f"pick {'an' if what[0] in 'aeo' else 'a'} {what}" if under is None else f"pick the {what}"),
                ("Right-click", "cancel")] + look
    if under is None:
        if ctrl:
            return [("Ctrl+drag", "select all in a box")]
        chosen = v.sel_faces or v.sel_edges or v.sel_verts or v.sel_plane is not None
        return ([("Click", "select nothing")] if chosen else []) + look
    kind, name = under
    picked = {"corner": v.hover_vertex in v.sel_verts, "edge": v.hover_edge in v.sel_edges, "face": v.hover_face in v.sel_faces,
              "plane": v.hover_plane is not None and v.hover_plane == v.sel_plane}.get(kind, False)
    if ctrl and kind != "plane":
        return [("Ctrl+click", f"{'drop' if picked else 'add'} the {name}"), ("Ctrl+drag", "select all in a box")]
    out = [("Click", f"pick the {name}")]
    if kind == "edge":
        if picked or not v.sel_edges:
            out.append(("Drag", "round it, or bevel it outward"))
        out.append(("Double-click", "all joined smoothly to it"))
    elif kind == "region":
        out.append(("Drag", "extrude it"))
    elif kind == "face":
        if picked:
            out = [("Drag", "pull it out or push it in")]
        out.append(("Double-click", "the whole body"))
    out.append(("Right-click", "its tools"))
    return out + (look if not any(g == "Drag" for g, _ in out) else [])


def _in_sketch(win, mods) -> list[tuple[str, str]]:
    v, tool, ctrl = win.view, win.tool, bool(mods & Qt.ControlModifier)
    look = _view(win, True)
    if win._session is not None:
        return [("Enter", "keep it"), ("Right-click", "cancel")] + look
    if win._image_scale is not None:
        return [("Click", "place a point of the known length"), ("Esc", "cancel")]
    leave = [("Right-click", "put the tool away")]
    if tool == "select":
        hit = win.selector.sketch_under
        if hit is not None:
            if ctrl:
                return [("Ctrl+click", f"{'drop' if hit in v.sketch_sel else 'add'} it")]
            more = {"t": "change the text", "i": "change the image"}.get(hit[0], "all joined to it")
            return [("Click", "pick it"), ("Drag", "move it"), ("Double-click", more), ("Right-click", "its tools")]
        out = [("Click", "pick the area")] if win.hover_region is not None else []
        out.append(("Drag", "select all in a box"))
        if not v.sketch_sel and not win.sketch.selection:
            out.append(("Right-click", "finish the sketch"))
        return out + look
    if tool == "mirror":
        if not win.mirror_tool.picking:
            return [("Click", "pick the line to mirror across")] + leave
        return [("Click", "pick what to mirror"), ("Enter", "mirror it"), ("Right-click", "start over")]
    if tool in ONE_CLICK:
        return ONE_CLICK[tool] + leave
    if win.pending is None:
        out = [("Click", FIRST.get(tool, "draw"))]
        return out + ([] if ctrl else [("Ctrl", "without snapping")]) + leave
    s = win.sketcher
    does = NEXT.get(tool, "place the next point")
    if tool == "arc" and s._arc_start is not None:
        does = "end the arc"
    elif tool == "ellipse" and s._ellipse_major is not None:
        does = "set the other axis"
    out = [("Click", does)]
    if win.fields.active:
        out.append(("Type", "an exact size"))
    if tool == "spline":
        return out + [("Double-click", "finish"), ("Right-click", "finish")]
    return out + ([] if ctrl else [("Ctrl", "without snapping")]) + [("Right-click", "stop here" if tool == "line" else "drop it")]


class MouseHints(QObject):
    """The line in the status bar. Owner: the main window (win.mouse_hints)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.shown: list[tuple[str, str]] = []
        self.label = QLabel()
        self.label.setObjectName("mouseHints")
        self.label.setTextFormat(Qt.RichText)
        self.label.setMinimumWidth(1)  # (never what keeps the window wide)
        self.label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        win.statusBar().insertPermanentWidget(0, self.label)
        win.statusBar().messageChanged.connect(self.soon)
        win.tool_bar.active_changed.connect(self.soon)
        win.statusBar().installEventFilter(self)
        win.view.installEventFilter(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        self.soon()

    def soon(self, *_):
        if not self._timer.isActive():
            self._timer.start(WAIT)

    WATCHED = {QEvent.MouseMove, QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick,
               QEvent.KeyPress, QEvent.KeyRelease, QEvent.Resize, QEvent.Enter, QEvent.FocusIn}

    def eventFilter(self, obj, event) -> bool:
        if event.type() in self.WATCHED:
            self.soon()
        return False

    def _room(self) -> int:
        """The width there is for the hints beside the message and what else the bar holds."""
        bar = self.win.statusBar()
        used = QFontMetrics(bar.font()).horizontalAdvance(bar.currentMessage()) + 2 * GAP if bar.currentMessage() else 0
        used += sum(w.sizeHint().width() + 8 for w in (self.win._busy_label, self.win._stop_button) if w.isVisible())
        return bar.width() - used - 2 * GAP

    def refresh(self):
        c = style.ui(self.win.view.theme.name == "dark")
        fm, room, out, used = QFontMetrics(self.label.font()), self._room(), [], 0
        bold = self.label.font()
        bold.setBold(True)
        thick = QFontMetrics(bold)
        for gesture, does in hints(self.win, QApplication.keyboardModifiers()):
            wide = thick.horizontalAdvance(gesture) + fm.horizontalAdvance("  " + does) + (GAP if out else 0)
            if used + wide > room:
                break
            used += wide
            out.append((gesture, does))
        self.shown = out
        text = ("&nbsp;" * 5).join(f'<span style="color:{c.text}; font-weight:600">{escape(g)}</span>&nbsp; {escape(t)}'
                                  for g, t in out)
        if text != self.label.text():
            self.label.setText(text)
