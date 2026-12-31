"""Tool settings bar: the active tool's values and options along the bottom of the view.

Numbers can be typed (units, maths, variables) or dragged sideways (or moved with a slider
beside them, for a few); option words cycle when clicked; buttons do something there and then;
✓ (or Enter) finishes and ✕ (or Esc) cancels. The owner gets
``on_change(values)`` whenever every number is valid, so it can preview live.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QSlider, QToolButton,
                               QVBoxLayout, QWidget)

from . import icons, motion
from .style import card
from .units import Unit
from .value_box import ANGLE_STEP, SCRUB_START_PX, NumberField


WHITE, BLUE = "#ffffff", "#8fc1ff"  # (icons over the bar's dark glass, whatever the theme)


def set_button_text(b, text: str):
    """A button's text with its drawn icon in place of the symbol it starts with ("▶ Play" → ▶ icon,
    "Play"); text without an icon is shown as it is. The text given is kept as its "label"."""
    b.setProperty("label", text)
    name = icons.for_action(text)
    b.setText(icons.label(text) if name else text)
    b.setIcon(icons.icon(name, WHITE, BLUE) if name else QIcon())


@dataclass
class Number:
    key: str
    label: str
    value: float
    quantity: str = "length"  # "length" (mm), "angle" (degrees), "count" (a whole number) or "ratio"
    lo: float | None = None
    hi: float | None = None
    text: str | None = None  # shown instead of the value (a dimension's formula)
    slider: bool = False  # a slider beside it too, from lo to hi (both must be given)


@dataclass
class Choice:
    key: str
    label: str
    options: list[tuple[str, str]]  # (value, word shown)
    current: str
    menu: bool = False  # a list to pick from (for many options) instead of cycling on each click


@dataclass
class Button:
    key: str
    label: str  # the button's text
    run: Callable[[], None]
    tip: str = ""


@dataclass
class Words:
    key: str
    label: str
    text: str
    width: int = 180


class ScrubField(NumberField):
    """NumberField that also changes by dragging sideways (Shift: fine, Ctrl: coarse)."""

    HINT = "Type a value, or drag sideways. " + NumberField.HINT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scrub = None

    def scrub_step(self, modifiers) -> float:
        if self.quantity == "count":
            return 10.0 if modifiers & Qt.ControlModifier else 1.0
        if self.quantity == "ratio":
            return 0.001 if modifiers & Qt.ShiftModifier else 0.1 if modifiers & Qt.ControlModifier else 0.01
        step = ANGLE_STEP if self.quantity == "angle" else self.unit.snap / 10 * self.unit.mm
        if modifiers & Qt.ShiftModifier:
            step /= 10
        elif modifiers & Qt.ControlModifier:
            step *= 10
        return step

    def scrub_to(self, base: float, dx: float, modifiers=Qt.NoModifier) -> float:
        step = self.scrub_step(modifiers)
        v = round((base + dx * step) / step) * step
        if self.lo is not None:
            v = max(v, self.lo)
        if self.hi is not None:
            v = min(v, self.hi)
        self.setText(self.format(v))
        return v

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._scrub = {"x": e.globalPosition().x(), "base": self.value(), "active": False}
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        s = self._scrub
        if s is not None and s["base"] is not None and e.buttons() & Qt.LeftButton:
            dx = e.globalPosition().x() - s["x"]
            if s["active"] or abs(dx) > SCRUB_START_PX:
                s["active"] = True
                self.scrub_to(s["base"], dx, e.modifiers())
                return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        s, self._scrub = self._scrub, None
        if s is not None and s["active"]:
            self.selectAll()
            return
        super().mouseReleaseEvent(e)


class ToolSettingsBar(QFrame):
    """Bar of the active tool's settings, centred along the bottom of its parent (the view)."""

    active_changed = Signal(bool)  # shown for a tool (True) / put away (False)

    def __init__(self, parent: QWidget, unit_fn: Callable[[], Unit], variables_fn: Callable[[], dict]):
        super().__init__(parent)
        self._unit_fn = unit_fn
        self._variables_fn = variables_fn
        self.setObjectName("toolSettingsBar")
        self.setStyleSheet(card("toolSettingsBar"))
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 8, 8, 8)
        column.setSpacing(4)
        self._layout = QHBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self._layout)
        self.error_label = QLabel(self)  # (on a line of its own, or it would push ✓ out of a narrow window)
        self.error_label.setObjectName("error")
        self.hint_label = QLabel(self)
        self.hint_label.setObjectName("more")
        for note in (self.error_label, self.hint_label):
            note.hide()
            column.addWidget(note)
        self._hint = ""
        self._layout.setSpacing(8)
        self.fields: dict[str, ScrubField] = {}
        self.choices: dict[str, tuple[QPushButton, Choice]] = {}
        self.words: dict[str, QLineEdit] = {}
        self.buttons: dict[str, QPushButton] = {}
        self.sliders: dict[str, QSlider] = {}
        self._ranges: dict[str, tuple[float, float]] = {}
        self._labels: dict[str, QLabel] = {}
        self._on_change = self._on_finish = self._on_cancel = None
        self._error = None
        self.active = False
        parent.installEventFilter(self)
        self.hide()

    # -- session
    def begin(self, title: str, items: list, on_change: Callable[[dict], None],
              on_finish: Callable[[], None], on_cancel: Callable[[], None]):
        """Show the settings for a tool; replaces whatever the bar showed before."""
        self._clear()
        self._on_change, self._on_finish, self._on_cancel = on_change, on_finish, on_cancel
        lbl = QLabel(title, self)
        lbl.setObjectName("title")
        self._layout.addWidget(lbl)
        first = None
        for item in items:
            if isinstance(item, Button):
                b = QPushButton(self)
                set_button_text(b, item.label)
                b.setToolTip(item.tip or item.label)
                b.clicked.connect(lambda _=False, run=item.run: run())
                self.buttons[item.key] = b
                self._layout.addWidget(b)
                continue
            label = QLabel(item.label, self)
            self._labels[item.key] = label
            if isinstance(item, Number):
                self._layout.addWidget(label)
                f = ScrubField(item.value, item.quantity, self._unit_fn(), self._variables_fn(),
                               item.lo, item.hi, parent=self)
                if item.text:
                    f.setText(item.text)
                f.setFixedWidth(84)
                f.textChanged.connect(self._changed)
                f.validity_changed.connect(self._update_tick)
                f.returnPressed.connect(self.finish)
                self.fields[item.key] = f
                self._layout.addWidget(f)
                first = first or f
                if item.slider and item.lo is not None and item.hi is not None and item.hi > item.lo:
                    self._add_slider(item, f)
            elif isinstance(item, Words):
                self._layout.addWidget(label)
                e = QLineEdit(item.text, self)
                e.setFixedWidth(item.width)
                e.textChanged.connect(self._changed)
                e.returnPressed.connect(self.finish)
                self.words[item.key] = e
                self._layout.addWidget(e)
                first = first or e
            else:
                self._layout.addWidget(label)
                b = QPushButton(self)
                if item.menu:
                    b.setToolTip("Click to pick one")
                    m = QMenu(b)
                    for value, word in item.options:
                        a = m.addAction(word, lambda k=item.key, v=value: (self._set_choice(k, v), self._changed()))
                        if isinstance(value, str) and value in icons.CHOICES:
                            a.setIcon(icons.icon(icons.CHOICES[value]))
                    b.setMenu(m)
                else:
                    b.setToolTip("Click to switch: " + " / ".join(word for _v, word in item.options))
                    b.clicked.connect(lambda _=False, k=item.key: self._cycle(k))
                self.choices[item.key] = (b, item)
                self._set_choice(item.key, item.current)
                self._layout.addWidget(b)
        self.tick = QToolButton(self)
        self.tick.setObjectName("primary")
        self.tick.setText("✓")
        self.tick.setIcon(icons.icon("ok", WHITE, WHITE))
        self.tick.setIconSize(QSize(20, 20))
        self.tick.setToolTip("Done (Enter)")
        self.tick.clicked.connect(self.finish)
        self.cross = QToolButton(self)
        self.cross.setText("✕")
        self.cross.setIcon(icons.icon("cancel", WHITE, BLUE))
        self.cross.setIconSize(QSize(20, 20))
        self.cross.setToolTip("Cancel (Esc)")
        self.cross.clicked.connect(self.cancel)
        self._layout.addWidget(self.tick)
        self._layout.addWidget(self.cross)
        self.active = True
        self._error = None
        self.active_changed.emit(True)
        self._update_tick()
        self.show()
        self.raise_()
        self._place()
        motion.rise(self)
        if first is not None:
            first.setFocus()
            first.selectAll()

    SLIDER_STEPS = 1000

    def _add_slider(self, item: Number, f: ScrubField):
        """A slider from item.lo to item.hi that moves with the number (and the number with it)."""
        s = QSlider(Qt.Horizontal, self)
        s.setRange(0, self.SLIDER_STEPS)
        s.setFixedWidth(150)
        s.setToolTip(f"Drag through {item.lo:g} to {item.hi:g}")
        lo, hi = item.lo, item.hi

        def to_slider(*_):
            v = f.value()
            if v is not None:
                s.blockSignals(True)
                s.setValue(round((min(max(v, lo), hi) - lo) / (hi - lo) * self.SLIDER_STEPS))
                s.blockSignals(False)

        def from_slider(k: int):
            f.blockSignals(True)
            f.set_value(lo + (hi - lo) * k / self.SLIDER_STEPS)
            f.blockSignals(False)
            self._update_tick()
            self._changed()

        s.valueChanged.connect(from_slider)
        f.textChanged.connect(to_slider)
        to_slider()
        self.sliders[item.key] = s
        self._ranges[item.key] = (lo, hi)
        self._layout.addWidget(s)

    def end(self):
        self._clear()
        was = self.active
        self.active = False
        self.hide()
        if was:
            self.active_changed.emit(False)

    def values(self) -> dict | None:
        """Every setting by key (numbers in mm or degrees), or None while a number is invalid."""
        out = {}
        for key, f in self.fields.items():
            v = f.value()
            if v is None:
                return None
            out[key] = v
        for key, (_b, item) in self.choices.items():
            out[key] = item.current
        for key, e in self.words.items():
            out[key] = e.text()
        return out

    def text(self, key: str) -> str:
        """A number's text as typed."""
        return self.fields[key].text()

    def set_values(self, values: dict):
        """Set numbers and choices from outside (a handle on the model), then preview once."""
        for key, v in values.items():
            if key in self.fields:
                f = self.fields[key]
                f.blockSignals(True)
                f.set_value(v)
                f.blockSignals(False)
                if key in self.sliders:  # (it follows the number's text, whose signal was held)
                    s = self.sliders[key]
                    s.blockSignals(True)
                    lo, hi = self._ranges[key]
                    s.setValue(round((min(max(v, lo), hi) - lo) / (hi - lo) * self.SLIDER_STEPS))
                    s.blockSignals(False)
            elif key in self.choices and v in dict(self.choices[key][1].options):
                self._set_choice(key, v)
            elif key in self.words:
                e = self.words[key]
                e.blockSignals(True)
                e.setText(v)
                e.blockSignals(False)
        self._update_tick()
        self._changed()

    def show_item(self, key: str, visible: bool):
        """Show or hide one setting (and its label), e.g. one that doesn't apply to the choice made."""
        widget = (self.fields.get(key) or self.words.get(key) or self.buttons.get(key)
                  or (self.choices[key][0] if key in self.choices else None))
        if widget is None or widget.isVisibleTo(self) == visible:
            return
        widget.setVisible(visible)
        if key in self._labels:
            self._labels[key].setVisible(visible)
        if key in self.sliders:
            self.sliders[key].setVisible(visible)
        self._place()

    def set_error(self, message: str | None):
        """Show why the current settings fail; ✓ stays off until they work."""
        self._error = message
        if not self.active:
            return
        self.error_label.setText(message or "")
        self.error_label.setVisible(bool(message))
        self.hint_label.setVisible(bool(self._hint) and not message)
        self._update_tick()
        self._place()

    def set_hint(self, text: str):
        """Say what else can be done while these settings are open ("": nothing)."""
        self._hint = text
        self.hint_label.setText(text)
        self.hint_label.setVisible(bool(text) and not self._error)
        self._place()

    def finish(self):
        if self.active and self.values() is not None and not self._error and self._on_finish:
            self._on_finish()

    def cancel(self):
        if self.active and self._on_cancel:
            self._on_cancel()

    # -- internals
    def _changed(self, *_):
        self._place()
        v = self.values()
        if v is not None and self._on_change:
            self._on_change(v)

    def _cycle(self, key: str):
        _b, item = self.choices[key]
        values = [v for v, _w in item.options]
        self._set_choice(key, values[(values.index(item.current) + 1) % len(values)])
        self._changed()

    def _set_choice(self, key: str, value: str):
        b, item = self.choices[key]
        item.current = value
        b.setText(dict(item.options)[value])
        name = icons.CHOICES.get(value) if isinstance(value, str) else None
        b.setIcon(icons.icon(name, WHITE, BLUE) if name else QIcon())

    def _update_tick(self, *_):
        if self.active:
            self.tick.setEnabled(self.values() is not None and not self._error)

    def _clear(self):
        while self._layout.count():
            w = self._layout.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self.fields, self.choices, self.words, self._labels = {}, {}, {}, {}
        self.buttons, self.sliders, self._ranges = {}, {}, {}
        self._hint = ""
        for note in (self.error_label, self.hint_label):
            note.setText("")
            note.hide()

    def _place(self):
        p = self.parentWidget()
        motion.settle(self)
        for note in (self.error_label, self.hint_label):  # (a long one on more lines, no wider than the view)
            note.setWordWrap(False)
            note.setMinimumHeight(0)
            if note.sizeHint().width() > p.width() - 46:
                note.setWordWrap(True)
                note.setMinimumHeight(note.heightForWidth(p.width() - 46))
        self.setMaximumWidth(max(p.width() - 4, self._layout.sizeHint().width() + 22))
        self.adjustSize()
        self.move(max((p.width() - self.width()) // 2, 0), max(p.height() - self.height() - 14, 0))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Resize and self.active:
            self._place()
        return False
