import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import shortcuts
from rcad.app import MainWindow

from test_holes import drill, plate


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = plate()
    drill(w.doc, at=(5.0, 5.0, 10.0))
    w.rebuild()
    w.refresh()
    return w


def press(w, key, mods=Qt.NoModifier, text=""):
    QTest.keyClick(w.view, key, mods) if not text else w.view.keyPressEvent(
        QKeyEvent(QEvent.KeyPress, key, mods, text))


def test_every_shortcut_names_something_the_window_does(qapp):
    w = MainWindow()
    for mode, key, what, action in shortcuts.SHORTCUTS:
        if action is None or action == "fit":
            continue
        kind, _, name = action.partition(":")
        if kind == "tool":
            assert name in w.tool_actions, key
        elif kind == "constraint":
            assert name in w.CONSTRAINT_LABELS, key
        else:
            assert callable(getattr(w, action)), key
    keys = [(m, k) for m, k, _, _ in shortcuts.SHORTCUTS]
    assert len(keys) == len(set(keys))  # no key twice in a mode


def test_key_names():
    def ev(key, mods=Qt.NoModifier, text=""):
        return QKeyEvent(QEvent.KeyPress, key, mods, text)
    assert shortcuts.key_name(ev(Qt.Key_L, text="l")) == "L"
    assert shortcuts.key_name(ev(Qt.Key_A, Qt.ShiftModifier, "A")) == "Shift+A"
    assert shortcuts.key_name(ev(Qt.Key_L, Qt.ControlModifier)) is None  # left to the menus
    assert shortcuts.key_name(ev(Qt.Key_Question, Qt.ShiftModifier, "?")) == "?"
    assert shortcuts.key_name(ev(Qt.Key_F1)) == "?"
    assert shortcuts.key_name(ev(Qt.Key_5, text="5")) is None


def test_sketch_keys_pick_tools_and_constrain(win):
    win._sketch_on_plane("Top")
    assert win.mode == "sketch"
    for key, mods, tool in ((Qt.Key_L, Qt.NoModifier, "line"), (Qt.Key_R, Qt.NoModifier, "rect"),
                            (Qt.Key_C, Qt.NoModifier, "circle"), (Qt.Key_A, Qt.ShiftModifier, "tarc"),
                            (Qt.Key_T, Qt.NoModifier, "trim"), (Qt.Key_S, Qt.NoModifier, "select")):
        press(win, key, mods)
        assert win.tool == tool and win.tool_actions[tool].isChecked()
    sk = win.sketch
    a, b = sk.add_point(0, 0), sk.add_point(30, 5)
    line = sk.add_line(a, b)
    win.view.sketch_sel = {("l", line)}
    press(win, Qt.Key_D)
    assert [c.kind for c in sk.constraints] == ["distance"]
    press(win, Qt.Key_H)
    assert [c.kind for c in sk.constraints] == ["distance", "horizontal"]


def test_model_keys_start_tools_from_the_selection(win):
    m = win.doc.mesh
    top = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[2] > 0.9)
    win.view.sel_faces = {top}
    press(win, Qt.Key_U)  # push/pull the top face
    assert win.tool_bar.active
    win.tool_bar.cancel()
    win.view.sel_faces = {top}
    press(win, Qt.Key_S)  # a sketch on it
    assert win.mode == "sketch" and win.sketch.plane.origin[2] == pytest.approx(10)
    win.finish_sketch()
    assert win.mode == "model"
    wall = next(i for i, f in enumerate(win.doc.mesh.faces) if f.normal is None)
    win.view.sel_faces = {wall}
    press(win, Qt.Key_M, Qt.ShiftModifier)  # Shift+M on a hole's wall: mirror the hole
    assert win.tool_bar.active and win.doc.features[-1].pattern["type"] == "mirror"
    win.tool_bar.cancel()
    win.view.sel_faces = set(range(len(win.doc.mesh.faces)))
    press(win, Qt.Key_M, Qt.ShiftModifier)  # on a whole body: mirror the body
    assert win.tool_bar.active and win.doc.features[-1].kind == "mirror"
    win.tool_bar.cancel()
    press(win, Qt.Key_W)  # nothing selected: a plane 10 above XY
    assert win.doc.features[-1].kind == "plane"


def test_the_cheat_sheet(win):
    press(win, Qt.Key_Question, Qt.ShiftModifier, "?")
    sheet = win.cheat_sheet
    assert sheet.isVisibleTo(win) and "Model shortcuts" in sheet.text() and "Fillet the selected edges" in sheet.text()
    press(win, Qt.Key_L)  # any key closes it (and does nothing else)
    assert not sheet.isVisibleTo(win)
    win._sketch_on_plane("Top")
    press(win, Qt.Key_F1)
    assert "Sketch shortcuts" in sheet.text() and "Tangent arc" in sheet.text()
    win.cancel()  # Esc closes it first, before stepping out of the sketch
    assert not sheet.isVisibleTo(win) and win.mode == "sketch"
    from PySide6.QtGui import QAction
    next(a for a in win.findChildren(QAction) if a.text() == "⌨ Keys").trigger()  # the tool line's button
    assert sheet.isVisibleTo(win) and "Sketch shortcuts" in sheet.text()


def test_letters_go_to_a_value_box_only_when_they_can_start_a_value(win):
    win.doc.variables = {"wall": 2.0}
    win.view.variables_source = lambda: win.doc.variables
    assert win.view._starts_value("w") and win.view._starts_value("3") and win.view._starts_value("-")
    assert not win.view._starts_value("f")  # no variable starts with f: it stays a shortcut
