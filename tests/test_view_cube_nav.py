"""View cube navigation: quarter turns and rolls from the buttons under it, a double-click on it fits
the model, and saved views kept in the project."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.camera import Camera
from rcad.kernel import Document


def _front():
    cam = Camera()
    cam.look_at_plane((0, 0, 0), (0, -1, 0), (1, 0, 0))  # looking at the front, Z up
    return cam


@pytest.mark.parametrize("axis, deg, back, up", [
    ("up", 90, (1, 0, 0), (0, 0, 1)),  # the right side comes round to face us
    ("up", -90, (-1, 0, 0), (0, 0, 1)),
    ("right", -90, (0, 0, 1), (0, 1, 0)),  # looking down from above
    ("right", 90, (0, 0, -1), (0, -1, 0)),
    ("roll", 90, (0, -1, 0), (1, 0, 0)),  # the model turns counter-clockwise on screen: its right is now up
])
def test_quarter_turns(axis, deg, back, up):
    cam = _front()
    cam.turn(axis, deg)
    assert cam.back == pytest.approx(back, abs=1e-9) and cam.up == pytest.approx(up, abs=1e-9)
    assert np.cross(cam.up, cam.back) == pytest.approx(cam.right)
    cam.turn(axis, -deg)
    assert cam.back == pytest.approx((0, -1, 0), abs=1e-9)


def test_views_are_saved_in_the_project():
    cam = _front()
    cam.target, cam.dist = np.array([5.0, 6, 7]), 42.0
    doc = Document()
    doc.views["Side"] = cam.state()
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    other = Camera()
    other.set_state(again.views["Side"])
    assert other.back == pytest.approx(cam.back) and other.dist == 42 and other.target == pytest.approx([5, 6, 7])
    assert "views" not in Document().to_dict()
    bad = doc.to_dict()
    bad["views"] = {"x": {"dist": 1}}
    assert Document.from_dict(bad, rebuild=False).views == {}


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    return win


def _press(view, x, y, double=False):
    p = QPointF(x, y)
    kind = QEvent.MouseButtonDblClick if double else QEvent.MouseButtonPress
    ev = QMouseEvent(kind, p, p, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    (view.mouseDoubleClickEvent if double else view.mousePressEvent)(ev)
    rel = QMouseEvent(QEvent.MouseButtonRelease, p, p, Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    view.mouseReleaseEvent(rel)


def test_the_buttons_and_a_double_click_on_the_cube(w):
    v = w.view
    v._place_cube_buttons()  # (shown, the window does this as it is sized)
    x, y, size = v._cube_rect()
    buttons = list(v.cube_buttons.values())
    assert len(buttons) == 7 and all(b.y() == y + size + 2 for b in buttons)
    assert x <= buttons[0].x() and buttons[-1].x() + buttons[-1].width() <= x + size
    v.camera.look_at_plane((0, 0, 0), (0, -1, 0), (1, 0, 0))
    v.cube_buttons[("up", 90)].click()
    assert v.camera.back == pytest.approx((1, 0, 0), abs=1e-9)
    v.mesh = type("M", (), {"verts": np.array([[0, 0, 0], [100, 50, 20]], float)})()
    v.camera.target, v.camera.dist = np.array([500.0, 0, 0]), 7.0
    _press(v, x + size / 2, y + size / 2)
    _press(v, x + size / 2, y + size / 2, double=True)
    assert v.camera.target == pytest.approx([50, 25, 10]) and v.camera.dist > 100


def test_saving_going_back_and_deleting(w):
    v = w.view
    v.camera.look_at_plane((1, 2, 3), (0, 0, 1), (1, 0, 0), 55)
    w.save_view("Plan")
    assert w.dirty and "Plan" in w.doc.views
    v.camera.turn("up", 90)
    w.go_to_view("Plan")
    assert v.camera.back == pytest.approx((0, 0, 1)) and v.camera.dist == 55
    w.delete_view("Plan")
    assert w.doc.views == {}
