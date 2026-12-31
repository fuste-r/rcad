"""Variable tags on the model: a tag "wall = 5 mm" wherever a variable acts (a sketch dimension or
a step size typed with it). Hovering a tag outlines the step it drives; a click types a new value;
dragging it sideways changes the variable with the model following live. One undo step each."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QLineEdit

from .typed_values import parse_length
from .value_box import SCRUB_START_PX
from .viewport import dimension_spot

STYLE = ("color: #ffffff; background: rgba(120,60,170,200); border: 1px solid rgba(255,255,255,70);"
         " border-radius: 9px; padding: 1px 7px; font-weight: 600;")
HOVER = ("color: #ffffff; background: rgba(160,90,220,235); border: 1px solid #ffffff;"
         " border-radius: 9px; padding: 1px 7px; font-weight: 600;")


@dataclass
class Place:
    name: str  # the variable
    step: int  # the step it acts in
    cid: int | None  # the sketch dimension (index), or None for the step's size
    point: np.ndarray  # world point the tag sits at


def step_spot(doc, i: int) -> np.ndarray | None:
    """A world point on (or by) what step i makes, for its tag; None if it has no place to show."""
    f = doc.features[i]
    if f.kind in ("extrude", "revolve") and 0 <= f.sketch_ref < len(doc.features):
        sk = doc.features[f.sketch_ref].sketch
        if sk is not None and sk.points:
            u, v = np.mean(np.asarray(sk.points, float), axis=0)
            p = np.asarray(sk.plane.to3d(u, v), float)
            if f.kind == "extrude":  # halfway along the extrusion
                p = p + np.asarray(sk.plane.normal, float) * (-f.value if f.flip else f.value) / 2
            return p
    if f.face is not None:
        return np.asarray(f.face[0], float)
    if f.edges:
        return np.mean(np.asarray(f.edges, float), axis=0)
    m = doc.mesh
    if m is not None and i < doc.applied:
        faces, _ = doc.step_outline(i)
        if faces:
            return np.mean([m.face_point(k) for k in faces], axis=0)
    return None


def tag_places(doc) -> list[Place]:
    """Every place a variable acts in the applied steps, with where its tag goes."""
    places = []
    for name, uses in doc.variable_uses().items():
        for step, cid in uses:
            if step >= doc.applied:
                continue
            f = doc.features[step]
            point = None
            try:
                if cid is not None:
                    c = f.sketch.constraints[cid]
                    uv = dimension_spot(f.sketch, c)
                    if uv is None and c.kind == "expression":  # between the two points it spaces
                        uv = tuple(np.mean([f.sketch.points[r] for r in c.refs[:2]], axis=0))
                    point = None if uv is None else np.asarray(f.sketch.plane.to3d(*uv), float)
                else:
                    point = step_spot(doc, step)
            except Exception:  # a dimension whose geometry is gone: no tag
                point = None
            if point is not None:
                places.append(Place(name, step, cid, point))
    return places


class VarTag(QLabel):
    """One variable's tag on the model."""

    def __init__(self, view, owner):
        super().__init__(view)
        self.owner = owner
        self.place: Place | None = None
        self._press = None  # (x at press, value at press, scrubbing)
        self.setCursor(Qt.SizeHorCursor)
        self.setStyleSheet(STYLE)

    def set_place(self, place: Place, text: str, tip: str):
        self.place = place
        if self.text() != text:
            self.setText(text)
            self.adjustSize()
        self.setToolTip(tip)

    def enterEvent(self, e):
        self.setStyleSheet(HOVER)
        if self.place is not None:
            self.owner.show_step(self.place.step)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.setStyleSheet(STYLE)
        self.owner.show_step(None)
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.place is not None:
            self._press = [e.globalPosition().x(), self.owner.doc.variables.get(self.place.name, 0.0), False]
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        p = self._press
        if p is None:
            return
        if not e.buttons() & Qt.LeftButton:  # the release went elsewhere (held while a rebuild ran)
            self._release()
            return
        dx = e.globalPosition().x() - p[0]
        if p[2] or abs(dx) > SCRUB_START_PX:
            p[2] = True
            self.owner.scrub_variable(self.place.name, self.owner.variable_scrub_to(p[1], dx, e.modifiers()))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._release()

    def _release(self):
        p, self._press = self._press, None
        if p is None or self.place is None:
            return
        if p[2]:
            self.owner.end_variable_scrub()
        else:
            self.owner.edit_variable_tag(self)


class VariableTagsMixin:
    """Mixed into MainWindow."""

    def _init_variable_tags(self):
        self.show_variable_tags = True
        self._var_tags: list[VarTag] = []
        self._var_places: list[Place] = []
        self._var_key = None
        self._var_scrub = None
        self._var_editor: QLineEdit | None = None
        self.view.paint_hooks.append(self._place_variable_tags)

    # -- showing them
    def variable_places(self) -> list[Place]:
        """The tags to show now (worked out again only when the document changed)."""
        doc = self.doc
        if self.mode != "model" or not self.show_variable_tags or not doc.variables:
            return []
        key = (id(doc), id(doc.mesh), doc.applied, tuple(sorted(doc.variables.items())),
               tuple(doc._feature_version(f) for f in doc.features))
        if key != self._var_key:
            self._var_key = key
            self._var_places = tag_places(doc)
        return self._var_places

    def _place_variable_tags(self):
        places = self.variable_places()
        v = self.view
        shown = 0
        if places:
            xy = v.camera.project(np.array([p.point for p in places]), v.width(), v.height())
            uses = {}
            for p in places:
                uses.setdefault(p.name, []).append(p)
            for p, (x, y) in zip(places, xy):
                if np.isnan(x) or np.isnan(y):
                    continue
                while len(self._var_tags) <= shown:
                    self._var_tags.append(VarTag(v, self))
                tag = self._var_tags[shown]
                value = self.doc.variables.get(p.name, 0.0)
                where = ", ".join(self._use_name(q) for q in uses[p.name])
                tag.set_place(p, f"{p.name} = {self.unit.fmt(value)}",
                              f"{p.name} acts in {where}.\nClick to type a value; drag sideways to change it "
                              "(Shift: fine, Ctrl: coarse).")
                tag.move(int(x) - tag.width() // 2, int(y) - tag.height() // 2)
                tag.show()
                tag.raise_()
                shown += 1
        for tag in self._var_tags[shown:]:
            tag.hide()
            tag.place = None

    def _use_name(self, place: Place) -> str:
        f = self.doc.features[place.step]
        if place.cid is not None:
            return f"{f.name or 'a sketch'} (a dimension)"
        return f"step {place.step} ({f.label(self.unit)})"

    def visible_variable_tags(self) -> list[VarTag]:
        return [t for t in self._var_tags if t.place is not None and not t.isHidden()]

    # -- changing a variable from its tag
    def variable_scrub_to(self, base: float, dx: float, modifiers=Qt.NoModifier) -> float:
        step = self.unit.snap / 10 * self.unit.mm
        if modifiers & Qt.ShiftModifier:
            step /= 10
        elif modifiers & Qt.ControlModifier:
            step *= 10
        return round((base + dx * step) / step) * step

    def scrub_variable(self, name: str, value: float):
        """Dragging a tag: the variable takes `value` and the model follows (rebuilds that can't keep
        up are skipped to the latest value)."""
        if self._var_scrub is None:
            self._settle_session()
            self._var_scrub = {"before": self.doc.to_dict(), "pending": None, "running": False, "ended": False}
        s = self._var_scrub
        s["pending"] = (name, value)
        if s["running"]:
            return
        s["running"] = True
        try:
            while s["pending"] is not None and self._var_scrub is s:
                (n, v), s["pending"] = s["pending"], None
                values = dict(self.doc.variables)
                values[n] = v
                try:
                    self.doc.follow_variables(values)
                except ValueError as error:
                    self.statusBar().showMessage(f"{n} can't be {self.unit.fmt(v)}: {error}", 4000)
                    continue
                if not self.rebuild():  # stopped: the document went back
                    self._var_scrub = None
                    return
        finally:
            s["running"] = False
        if s["ended"]:
            self._end_scrub(s)

    def end_variable_scrub(self):
        s = self._var_scrub
        if s is None:
            return
        s["ended"] = True
        if not s["running"]:
            self._end_scrub(s)

    def _end_scrub(self, s):
        if self._var_scrub is s:
            self._var_scrub = None
        if self.doc.to_dict() != s["before"]:
            self._undo.append(s["before"])
            self._redo.clear()

    def edit_variable_tag(self, tag: VarTag):
        """A click on a tag: type the variable's new value there (units, maths, other variables)."""
        name = tag.place.name
        self.close_variable_editor()
        ed = QLineEdit(self.view)
        ed.setText(self.unit.fmt(self.doc.variables.get(name, 0.0)).replace(" ", ""))
        ed.selectAll()
        ed.setToolTip(f"New value for {name}: units, maths and other variables work. Enter keeps it, Esc cancels")
        ed.setFixedWidth(max(110, tag.width()))
        ed.move(tag.x(), tag.y())
        ed.returnPressed.connect(lambda: self._typed_variable(name, ed))
        ed.installEventFilter(self)
        self._var_editor = ed
        ed.show()
        ed.setFocus()

    def _typed_variable(self, name: str, ed: QLineEdit):
        others = {k: v for k, v in self.doc.variables.items() if k != name}
        try:
            value = parse_length(ed.text(), self.unit, others)
        except ValueError as error:
            self.statusBar().showMessage(str(error), 4000)
            return
        self.close_variable_editor()
        values = dict(self.doc.variables)
        values[name] = value
        self.set_variables(values)

    def close_variable_editor(self):
        ed, self._var_editor = self._var_editor, None
        if ed is not None:
            ed.hide()
            ed.deleteLater()
            self.view.setFocus()

    def _variable_editor_key(self, event) -> bool:
        """Esc in the tag's editor closes it (from MainWindow.eventFilter)."""
        if event.key() == Qt.Key_Escape:
            self.close_variable_editor()
            return True
        return False
