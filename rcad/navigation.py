"""Mouse navigation presets matching other CAD programs, and the orbit centre.

A preset says which held mouse buttons and modifier key orbit, pan or zoom the view. The left
button always selects and drags geometry; in rCad's own preset a left drag on the model (not in a
sketch) orbits, and in the others a left drag on empty space draws a selection box, as they do.
Alt + left drag orbits in every preset, so there is always a way round with one button.

The orbit centre is the view's target unless one is set: the "O" key sets it to the model point
under the pointer (again with nothing under the pointer, or fitting the view, clears it), and the
"orbit about the pointer" option sets it from wherever each orbit drag starts."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QMenu, QToolButton

L, M, R = Qt.LeftButton, Qt.MiddleButton, Qt.RightButton
NONE, SHIFT, CTRL, ALT = "", "shift", "ctrl", "alt"


@dataclass(frozen=True)
class Preset:
    label: str
    rules: tuple  # ((buttons, modifier, action), ...): buttons is a tuple of the held buttons
    summary: str  # for the menu
    left_orbits: bool = False  # a plain left drag on the model orbits (rCad's own way)


PRESETS = {
    "rcad": Preset("rCad", (((R,), NONE, "orbit"), ((M,), NONE, "pan"), ((L,), SHIFT, "pan"),
                            ((R,), SHIFT, "pan"), ((M,), CTRL, "zoom")),
                   "left or right drag: orbit · middle or Shift+left: pan", left_orbits=True),
    "onshape": Preset("Onshape", (((R,), NONE, "orbit"), ((M,), NONE, "pan"), ((R,), CTRL, "pan")),
                      "right drag: orbit · middle or Ctrl+right: pan"),
    "fusion": Preset("Fusion 360", (((M,), SHIFT, "orbit"), ((M,), NONE, "pan")),
                     "Shift+middle: orbit · middle: pan"),
    "solidworks": Preset("SolidWorks", (((M,), NONE, "orbit"), ((M,), CTRL, "pan"), ((M,), SHIFT, "zoom")),
                         "middle: orbit · Ctrl+middle: pan · Shift+middle: zoom"),
    "blender": Preset("Blender", (((M,), NONE, "orbit"), ((M,), SHIFT, "pan"), ((M,), CTRL, "zoom")),
                      "middle: orbit · Shift+middle: pan · Ctrl+middle: zoom"),
    "freecad": Preset("FreeCAD", (((M, L), NONE, "orbit"), ((M, R), NONE, "orbit"), ((M,), NONE, "pan")),
                      "middle+left or middle+right: orbit · middle: pan"),
    "rhino": Preset("Rhino", (((R,), NONE, "orbit"), ((R,), SHIFT, "pan"), ((R,), CTRL, "zoom")),
                    "right drag: orbit · Shift+right: pan · Ctrl+right: zoom"),
}
DEFAULT = "rcad"


def _modifier(mods) -> str:
    for key, flag in ((SHIFT, Qt.ShiftModifier), (CTRL, Qt.ControlModifier), (ALT, Qt.AltModifier)):
        if mods & flag:
            return key
    return NONE


def action(preset: str, buttons, mods, sketching: bool = False) -> str | None:
    """"orbit", "pan", "zoom" or None for a drag with `buttons` held and modifier keys `mods`."""
    p = PRESETS.get(preset, PRESETS[DEFAULT])
    held = {b for b in (L, M, R) if buttons & b}
    mod = _modifier(mods)
    for want, m, what in p.rules:  # chords first: the rule naming the most buttons wins
        if len(want) > 1 and held == set(want) and m == mod:
            return what
    for want, m, what in p.rules:
        if len(want) == 1 and held == set(want) and m == mod:
            return what
    if held == {L} and mod == ALT:
        return "orbit"
    if held == {L} and mod == NONE and p.left_orbits and not sketching:
        return "orbit"
    return None


class Settings:
    """The navigation choices, kept between runs (QSettings)."""

    KEYS = {"preset": DEFAULT, "orbit_at_pointer": False, "zoom_at_pointer": True, "reverse_wheel": False}

    def __init__(self, load: bool = True):
        for k, v in self.KEYS.items():
            setattr(self, k, v)
        if load:
            s = QSettings("rcad", "rcad")
            for k, v in self.KEYS.items():
                got = s.value(f"nav/{k}", v)
                setattr(self, k, str(got).lower() in ("true", "1") if isinstance(v, bool) else str(got))
            if self.preset not in PRESETS:
                self.preset = DEFAULT

    def save(self):
        s = QSettings("rcad", "rcad")
        for k in self.KEYS:
            s.setValue(f"nav/{k}", getattr(self, k))


class NavigationMixin:
    """The 🖱 menu on the file tool bar, and the O key. Expects self.view (Viewport)."""

    def _build_nav_button(self, toolbar):
        btn = QToolButton()
        btn.setText("🖱")
        btn.setToolTip("Mouse navigation: which buttons orbit, pan and zoom, and the orbit centre")
        btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(btn)
        group = QActionGroup(menu)
        self.nav_actions = {}
        for key, p in PRESETS.items():
            a = QAction(f"{p.label}  —  {p.summary}", menu, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self.set_nav(preset=k))
            group.addAction(a)
            menu.addAction(a)
            self.nav_actions[key] = a
        menu.addSeparator()
        for key, text in (("orbit_at_pointer", "Orbit about the point under the pointer"),
                          ("zoom_at_pointer", "Zoom at the pointer"),
                          ("reverse_wheel", "Reverse the wheel")):
            a = QAction(text, menu, checkable=True)
            a.triggered.connect(lambda on, k=key: self.set_nav(**{k: on}))
            menu.addAction(a)
            self.nav_actions[key] = a
        menu.addSeparator()
        menu.addAction("Clear the orbit centre (O on empty space)", self.clear_orbit_centre)
        btn.setMenu(menu)
        toolbar.addWidget(btn)
        self.nav_button = btn
        self._sync_nav_menu()

    def _sync_nav_menu(self):
        nav = self.view.nav
        for key, a in self.nav_actions.items():
            a.setChecked(nav.preset == key if key in PRESETS else bool(getattr(nav, key)))

    def set_nav(self, save: bool = True, **changes):
        nav = self.view.nav
        for k, v in changes.items():
            if k not in Settings.KEYS or (k == "preset" and v not in PRESETS):
                raise ValueError(f"no navigation setting {k}={v!r}")
            setattr(nav, k, v)
        if save:
            nav.save()
        self._sync_nav_menu()
        if "preset" in changes:
            self.statusBar().showMessage(f"Mouse: {PRESETS[nav.preset].label} — {PRESETS[nav.preset].summary}", 6000)

    def set_orbit_centre(self):
        """The O key: orbit about the model point under the pointer, or stop doing so."""
        v = self.view
        pos = v.mapFromGlobal(v.cursor().pos())
        point = v.model_point(pos.x(), pos.y())
        if point is None:
            self.clear_orbit_centre()
            return
        v.pivot = point
        v.update()
        self.statusBar().showMessage("Orbiting about the marked point (O on empty space, or Home, to stop)", 6000)

    def clear_orbit_centre(self):
        self.view.pivot = None
        self.view.update()
        self.statusBar().showMessage("Orbiting about the middle of the view", 4000)
