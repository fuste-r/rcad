"""Single-key shortcuts for the model and the sketch. One table drives both the keys and the
cheat sheet (? or F1), so the sheet always lists what the keys do. The keys can be changed (Settings →
Keys): the changes are kept between runs, by mode and action, and the table as changed is `current()`.

A key only reaches here from the model view, never while a field or a value box is being typed in.
Keys with Ctrl, Alt or Meta are left to the menus (Ctrl+Z, Ctrl+S…)."""
from __future__ import annotations

import html
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from .style import PILL

# (mode: "model" | "sketch" | "both", key as shown, what it does, action name on the window or None
# when the key is handled elsewhere and only listed here)
SHORTCUTS = [
    ("model", "S", "Sketch on the selected face or plane (else on XY)", "shortcut_sketch"),
    ("model", "E", "Extrude the selected (or last) sketch", "extrude"),
    ("model", "Shift+E", "Cut: extrude the selected (or last) sketch, taken away from the bodies", "extrude_cut"),
    ("model", "R", "Revolve the selected (or last) sketch", "revolve"),
    ("model", "U", "Push/pull the selected face", "pushpull"),
    ("model", "H", "Hole where you clicked on the selected face", "hole"),
    ("model", "F", "Fillet the selected edges", "fillet"),
    ("model", "C", "Chamfer the selected edges", "chamfer"),
    ("model", "M", "Move the selected bodies", "move_bodies"),
    ("model", "Shift+M", "Mirror: the selected bodies, or the step that made the selected face", "shortcut_mirror"),
    ("model", "Shift+P", "Pattern the step that made the selected face", "pattern"),
    ("model", "W", "Construction plane from the selection", "construct_plane"),
    ("model", "Shift+W", "Construction axis from the selection", "construct_axis"),
    ("model", "P", "Show or hide the reference planes", None),
    ("model", "Delete", "Delete the highlighted step", "delete_feature"),
    ("model", "O", "Orbit about the model point under the pointer (O on empty space: about the middle again)",
     "set_orbit_centre"),
    ("sketch", "S", "Select", "tool:select"),
    ("sketch", "L", "Line", "tool:line"),
    ("sketch", "R", "Rectangle", "tool:rect"),
    ("sketch", "C", "Circle", "tool:circle"),
    ("sketch", "A", "Arc", "tool:arc"),
    ("sketch", "Shift+A", "Tangent arc", "tool:tarc"),
    ("sketch", "Shift+C", "Ellipse: click the centre, one axis's end, then how wide", "tool:ellipse"),
    ("sketch", "B", "Spline: click points; double-click, Enter or Esc finishes, the first point closes it", "tool:spline"),
    ("sketch", "Enter", "Finish the spline being drawn, or add the mirror images picked", "finish_shape"),
    ("sketch", "F", "Freehand: drag to draw; the stroke is cleaned up into lines, arcs, circles and curves",
     "tool:freehand"),
    ("sketch", "X", "Text: click where it starts, then type the words, size and font", "tool:text"),
    ("sketch", "I", "Reference image: a picture on the plane to trace over", "add_reference_image"),
    ("sketch", "Y", "Polygon (type the number of sides)", "tool:polygon"),
    ("sketch", "G", "Fillet: round the selected corner, or click corners", "sketch_fillet"),
    ("sketch", "Shift+G", "Chamfer: bevel the selected corners (or a whole outline), or click corners", "sketch_chamfer"),
    ("sketch", "T", "Trim", "tool:trim"),
    ("sketch", "Shift+T", "Split: the selected curves where others cross them, or click a curve to split it there",
     "sketch_split"),
    ("sketch", "J", "Project model edges: click an edge, or a face for all its edges", "tool:project"),
    ("sketch", "O", "Offset the selected curves", "offset_selection"),
    ("sketch", "M", "Move, turn or scale the selection", "move_sketch_selection"),
    ("sketch", "Shift+M", "Mirror: click the mirror line, then what to mirror; Enter adds it", "tool:mirror"),
    ("sketch", "Shift+P", "Pattern the selection (in a row, or round the point selected with it)",
     "pattern_sketch_selection"),
    ("sketch", "D", "Dimension the selection (length, distance, Ø, radius, or the angle or gap between two lines)", "shortcut_dimension"),
    ("sketch", "H", "Make the selected line(s) or points horizontal", "constraint:horizontal"),
    ("sketch", "V", "Make the selected line(s) or points vertical", "constraint:vertical"),
    ("sketch", "Q", "Construction geometry on or off", None),
    ("sketch", "E", "Finish the sketch and extrude it", "extrude_from_sketch"),
    ("sketch", "Shift+E", "Finish the sketch and cut with it", "cut_from_sketch"),
    ("sketch", "Delete", "Delete the selected sketch items", None),
    ("both", "/", "Find a tool by its name (or Ctrl+F)", "find_tool"),
    ("both", "Home", "Fit the model in view (and orbit about its middle)", "fit"),
    ("both", "Esc", "Step back: the half-drawn item, the tool, then out of the sketch", None),
    ("both", "? or F1", "This list", None),
]

DIMENSIONS = ("distance", "diameter", "radius", "angle", "spacing")
FIXED = ("Enter", "/", "Home", "Esc", "? or F1")  # (keys that stay as they are)
_overrides: dict[str, str] = {}  # "mode|action" -> key, the user's changes (see load / set_key)


def entry_id(mode: str, action: str | None) -> str:
    return f"{mode}|{action}"


def changeable(entry) -> bool:
    m, k, _what, action = entry
    return action is not None and k not in FIXED


def current() -> list[tuple]:
    """SHORTCUTS with the user's keys in place of the defaults."""
    return [(m, _overrides.get(entry_id(m, a), k) if changeable((m, k, w, a)) else k, w, a)
            for m, k, w, a in SHORTCUTS]


def normalize(text: str) -> str | None:
    """A typed key as SHORTCUTS writes it ("l" → "L", "shift+a" → "Shift+A", "del" → "Delete"), or
    None if it can't be a single-key shortcut (a letter, Shift and a letter, or Delete)."""
    t = text.strip().replace(" ", "")
    if not t:
        return None
    shift = t.lower().startswith("shift+")
    body = t[6:] if shift else t
    if len(body) == 1 and body.isalpha() and body.isascii():
        return f"Shift+{body.upper()}" if shift else body.upper()
    if not shift and body.lower() in ("delete", "del"):
        return "Delete"
    return None


def clash(mode: str, action: str, key: str) -> str | None:
    """What else the key does where this action's key works (None if it is free)."""
    for m, k, what, a in current():
        if a == action and m == mode:
            continue
        if k == key and (m == mode or "both" in (m, mode)):
            return what
    return None


def set_key(mode: str, action: str, key: str) -> str | None:
    """Give an action a new key; None if done, else why not."""
    entry = next((e for e in SHORTCUTS if e[0] == mode and e[3] == action), None)
    if entry is None or not changeable(entry):
        return "That key can't be changed."
    k = normalize(key)
    if k is None:
        return "A shortcut is a letter, Shift and a letter, or Delete."
    other = clash(mode, action, k)
    if other is not None:
        return f"{k} already does: {other}"
    if k == entry[1]:
        _overrides.pop(entry_id(mode, action), None)
    else:
        _overrides[entry_id(mode, action)] = k
    save()
    return None


def reset():
    _overrides.clear()
    save()


def load():
    """The user's keys, as saved (anything not understood, or clashing, is left at its default)."""
    import json
    from PySide6.QtCore import QSettings
    _overrides.clear()
    try:
        saved = json.loads(str(QSettings("rcad", "rcad").value("shortcuts", "{}")))
    except (TypeError, ValueError):
        return
    if not isinstance(saved, dict):
        return
    for ident, key in saved.items():
        mode, _, action = str(ident).partition("|")
        entry = next((e for e in SHORTCUTS if e[0] == mode and e[3] == action), None)
        k = normalize(str(key))
        if entry is not None and changeable(entry) and k is not None and clash(mode, action, k) is None:
            _overrides[ident] = k


def save():
    import json
    from PySide6.QtCore import QSettings
    QSettings("rcad", "rcad").setValue("shortcuts", json.dumps(_overrides))


def key_name(event) -> str | None:
    """The key as SHORTCUTS writes it ("L", "Shift+A", "Delete", "Home", "?"), or None for a key
    that is no shortcut (with Ctrl, Alt or Meta held, say)."""
    mods = event.modifiers()
    if mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
        return None
    k = event.key()
    if event.text() == "/":
        return "/"
    if event.text() == "?" or k == Qt.Key_F1:
        return "?"
    named = {Qt.Key_Home: "Home", Qt.Key_Delete: "Delete", Qt.Key_Return: "Enter", Qt.Key_Enter: "Enter"}
    if k in named:
        return named[k]
    if Qt.Key_A <= k <= Qt.Key_Z:
        letter = chr(ord("A") + k - Qt.Key_A)
        return f"Shift+{letter}" if mods & Qt.ShiftModifier else letter
    return None


def lookup(mode: str, key: str) -> str | None:
    """The action for a key in a mode ("model" or "sketch"), or None."""
    for m, k, _, action in current():
        if k == key and m in (mode, "both") and action is not None:
            return action
    return None


# the ribbon's tools (by name, as icons.label gives it) → the action whose key starts them
TOOLS = {
    "model": {"Sketch": "shortcut_sketch", "Extrude": "extrude", "Cut": "extrude_cut", "Revolve": "revolve",
              "Push/Pull": "pushpull", "Hole": "hole", "Fillet": "fillet", "Chamfer": "chamfer", "Move body": "move_bodies",
              "Move": "move_bodies", "Mirror body": "shortcut_mirror", "Mirror step": "shortcut_mirror", "Mirror": "shortcut_mirror",
              "Pattern": "pattern", "Plane": "construct_plane", "Axis": "construct_axis",
              "Delete feature": "delete_feature", "Fit": "fit"},
    "sketch": {"Select": "tool:select", "Line": "tool:line", "Rectangle": "tool:rect", "Circle": "tool:circle",
               "Arc": "tool:arc", "Tangent arc": "tool:tarc", "Ellipse": "tool:ellipse", "Spline": "tool:spline",
               "Freehand": "tool:freehand", "Text": "tool:text", "Polygon": "tool:polygon", "Trim": "tool:trim",
               "Project": "tool:project", "Mirror": "tool:mirror", "Fillet": "sketch_fillet", "Chamfer": "sketch_chamfer",
               "Split": "sketch_split", "Reference image…": "add_reference_image", "Offset": "offset_selection",
               "Move": "move_sketch_selection", "Pattern": "pattern_sketch_selection", "Horizontal": "constraint:horizontal",
               "Vertical": "constraint:vertical", "Extrude": "extrude_from_sketch", "Cut": "cut_from_sketch"}}
_IN_BRACKETS = re.compile(r"\s*\((?:(?:Ctrl|Alt|Shift)\+[^)]*|\? or F1|Home|[A-Z])\)$")


def key_of(mode: str, name: str) -> str:
    """The key that starts a tool, by the tool's name; "" when it has none."""
    if name in ("Construction", "Normal geometry"):
        return "Q"
    if name == "Keys":
        return "?"
    does = TOOLS.get(mode, {}).get(name)
    return next((k for m, k, _w, a in current() if a == does and m in (mode, "both")), "") if does else ""


def plain_tip(text: str) -> str:
    """What a tool does, without the key some tips end with."""
    return _IN_BRACKETS.sub("", text)


def tip(name: str, key: str, text: str) -> str:
    """A tool's tooltip: its name and key, then what it does."""
    text = plain_tip(text)
    keyed = f"&nbsp;&nbsp;&nbsp;<span style='color:#8a93a3'>{html.escape(key)}</span>" if key else ""
    said = f"<br>{html.escape(text)}" if text and text.lower() != name.lower() else ""
    return f"<div><b>{html.escape(name.rstrip('…'))}</b>{keyed}{said}</div>"


def sheet_html(mode: str) -> str:
    rows = [(k, what) for m, k, what, _ in current() if m in (mode, "both")]
    title = "Sketch shortcuts" if mode == "sketch" else "Model shortcuts"
    body = "".join(f"<tr><td style='padding:2px 14px 2px 0'><b>{k}</b></td><td>{what}</td></tr>" for k, what in rows)
    return (f"<div style='font-size:13px'><b>{title}</b><br><table>{body}</table>"
            f"<div style='color:#aab'>Any key or click closes this.</div></div>")


class CheatSheet(QLabel):
    """The shortcuts of the current mode, over the view; any key or click closes it."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("cheatSheet")
        self.setStyleSheet(f"#cheatSheet {{ {PILL} padding: 14px 18px; }}")
        self.setTextFormat(Qt.RichText)
        self.hide()

    def show_for(self, mode: str):
        self.setText(sheet_html(mode))
        self.adjustSize()
        p = self.parentWidget()
        self.move(max((p.width() - self.width()) // 2, 8), max((p.height() - self.height()) // 2, 8))
        self.show()
        self.raise_()

    def mousePressEvent(self, e):
        self.hide()


class ShortcutsMixin:
    """Mixed into MainWindow: runs the SHORTCUTS keys the model view passes on."""

    def _init_shortcuts(self):
        load()
        self.cheat_sheet = CheatSheet(self.view)
        self.view.cheat_sheet = self.cheat_sheet
        self.view.shortcut_handler = self.on_shortcut_key

    def on_shortcut_key(self, event) -> bool:
        """Run the shortcut for this key press; True if it was one (or it closed the cheat sheet)."""
        if not self.cheat_sheet.isHidden():
            self.cheat_sheet.hide()
            return True
        key = key_name(event)
        if key is None:
            return False
        if key == "Enter" and self.picks.asking:
            self.picks.go()
            return True
        if key == "Enter" and self.tool_bar.active:  # (after a click in the view while its settings are open)
            self.tool_bar.finish()
            return True
        if key == "?":
            self.cheat_sheet.show_for(self.mode)
            return True
        action = lookup(self.mode, key)
        if action is None:
            return False
        if action.startswith("tool:"):
            self.set_tool(action[5:])
        elif action.startswith("constraint:"):
            if self.view.sketch_sel:
                self.add_constraint(action.split(":")[1])
            else:
                self.statusBar().showMessage("Select the sketch items to constrain first.", 5000)
        elif action == "fit":
            self.view.glide(self.view.frame_all)
        else:
            getattr(self, action)()
        return True

    def shortcut_sketch(self):
        """S: a sketch on the selected flat face, plane or construction plane; on XY with none."""
        v = self.view
        if self.plane_step(v.sel_plane) is not None:
            self.sketch_on_step(self.plane_step(v.sel_plane))
        elif v.sel_plane is not None:
            self._sketch_on_plane(v.sel_plane)
        elif v.sel_faces:
            self._sketch_on_selected_face()
        else:
            self._sketch_on_plane("Top")

    def shortcut_mirror(self):
        """Shift+M: mirror the selected bodies; else the step that made the selected face."""
        if self._selected_bodies():
            self.mirror_bodies()
        else:
            self.mirror_step()

    def shortcut_dimension(self):
        """D: the dimension that fits the sketch selection (a line's length, two points' distance,
        a circle's Ø, an arc's radius)."""
        sel = sorted(self.view.sketch_sel)
        kinds = self.constraint_editor.quick_kinds(*([i for k, i in sel if k == c] for c in "plcase"))
        kind = next((k for k in kinds if k in DIMENSIONS), None)
        if kind is None:
            self.statusBar().showMessage("Select a line, two points, two lines, a circle or an arc to dimension.", 5000)
            return
        self.add_constraint(kind)
