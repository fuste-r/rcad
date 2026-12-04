"""Mouse navigation presets (which buttons orbit, pan and zoom), zooming at the pointer, and the
orbit centre (set with O, or from where each orbit drag starts)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import navigation
from rcad.camera import Camera
from rcad.navigation import L, M, R, action

NO, SH, CT, AL = Qt.NoModifier, Qt.ShiftModifier, Qt.ControlModifier, Qt.AltModifier


@pytest.mark.parametrize("preset, buttons, mods, want", [
    ("rcad", R, NO, "orbit"), ("rcad", L, NO, "orbit"), ("rcad", M, NO, "pan"), ("rcad", L, SH, "pan"),
    ("onshape", R, NO, "orbit"), ("onshape", M, NO, "pan"), ("onshape", R, CT, "pan"), ("onshape", L, NO, None),
    ("fusion", M, SH, "orbit"), ("fusion", M, NO, "pan"), ("fusion", R, NO, None),
    ("solidworks", M, NO, "orbit"), ("solidworks", M, CT, "pan"), ("solidworks", M, SH, "zoom"),
    ("blender", M, NO, "orbit"), ("blender", M, SH, "pan"), ("blender", M, CT, "zoom"),
    ("freecad", M | L, NO, "orbit"), ("freecad", M | R, NO, "orbit"), ("freecad", M, NO, "pan"),
    ("rhino", R, NO, "orbit"), ("rhino", R, SH, "pan"), ("rhino", R, CT, "zoom"),
    ("blender", L, AL, "orbit"),  # Alt + left orbits everywhere
])
def test_presets(preset, buttons, mods, want):
    assert action(preset, buttons, mods) == want


def test_a_left_drag_draws_in_a_sketch():
    assert action("rcad", L, NO, sketching=True) is None and action("rcad", R, NO, sketching=True) == "orbit"


def test_orbiting_about_a_point_keeps_it_on_screen():
    cam = Camera()
    pivot = np.array([30.0, -10, 5])
    before = cam.project(pivot[None], 800, 600)[0]
    cam.orbit(25, -15, pivot=pivot)
    assert cam.project(pivot[None], 800, 600)[0] == pytest.approx(before, abs=1e-6)
    assert np.linalg.norm(cam.eye - pivot) == pytest.approx(np.linalg.norm(Camera().eye - pivot))


@pytest.mark.parametrize("ortho", [False, True])
def test_zooming_at_a_point_keeps_it_on_screen(ortho):
    cam = Camera()
    cam.ortho = ortho
    p = np.array([20.0, 15, -4])
    before = cam.project(p[None], 800, 600)[0]
    cam.zoom_at(3, p)
    assert cam.dist == pytest.approx(120 * 0.9 ** 3)
    assert cam.project(p[None], 800, 600)[0] == pytest.approx(before, abs=1e-6)


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(navigation.Settings, "save", lambda self: None)  # leave the user's settings be
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.nav = navigation.Settings(load=False)
    win._sync_nav_menu()
    win.view.resize(800, 600)
    return win


def _drag(view, button, mods, a, b, held=None):
    pa, pb = QPointF(*a), QPointF(*b)
    view.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, pa, pa, button, held or button, mods))
    view.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, pb, pb, Qt.NoButton, held or button, mods))
    view.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, pb, pb, button, Qt.NoButton, mods))


def test_the_menu_and_a_drag_with_each_preset(w):
    v = w.view
    w.nav_actions["blender"].trigger()
    assert v.nav.preset == "blender" and w.nav_actions["blender"].isChecked()
    assert "Blender" in w.statusBar().currentMessage()
    back = v.camera.back.copy()
    _drag(v, Qt.RightButton, NO, (400, 300), (450, 300))
    assert v.camera.back == pytest.approx(back)  # right drag does nothing in Blender
    _drag(v, Qt.MiddleButton, NO, (400, 300), (450, 300))
    assert v.camera.back != pytest.approx(back)  # middle orbits
    target = v.camera.target.copy()
    _drag(v, Qt.MiddleButton, SH, (400, 300), (450, 320))
    assert v.camera.target != pytest.approx(target)  # Shift+middle pans
    dist = v.camera.dist
    _drag(v, Qt.MiddleButton, CT, (400, 300), (400, 250))
    assert v.camera.dist < dist  # Ctrl+middle zooms: up is in
    w.set_nav(preset="freecad")
    back = v.camera.back.copy()
    _drag(v, Qt.LeftButton, NO, (400, 300), (450, 300), held=Qt.LeftButton | Qt.MiddleButton)
    assert v.camera.back != pytest.approx(back)
    with pytest.raises(ValueError):
        w.set_nav(preset="cad9000")


def test_left_drag_on_empty_space_boxes_in_other_presets(w):
    v = w.view
    boxes = []
    v.box_selected.connect(lambda *a: boxes.append(a))
    back = v.camera.back.copy()
    _drag(v, Qt.LeftButton, NO, (100, 100), (200, 180))
    assert boxes == [] and v.camera.back != pytest.approx(back)  # rCad: a left drag orbits
    w.set_nav(preset="onshape")
    back = v.camera.back.copy()
    _drag(v, Qt.LeftButton, NO, (100, 100), (200, 180))
    assert len(boxes) == 1 and boxes[0][:4] == (100, 100, 200, 180) and v.camera.back == pytest.approx(back)


def test_orbit_centre_from_o_and_from_the_pointer(w, monkeypatch):
    v = w.view
    v.camera.look_at_plane((0, 0, 0), (0, -1, 0), (1, 0, 0), 100)
    hit = np.array([10.0, 0, 5])
    monkeypatch.setattr(v, "model_point", lambda x, y: hit if x > 0 else None)
    monkeypatch.setattr(v, "mapFromGlobal", lambda p: QPointF(5, 5).toPoint())
    w.set_orbit_centre()
    assert v.pivot is hit and "marked point" in w.statusBar().currentMessage()
    before = v.camera.project(hit[None], 800, 600)[0]
    _drag(v, Qt.RightButton, NO, (300, 300), (360, 330))
    assert v.camera.project(hit[None], 800, 600)[0] == pytest.approx(before, abs=1e-6)
    v.frame_all()  # fitting goes back to orbiting about the middle
    assert v.pivot is None
    w.set_orbit_centre()
    monkeypatch.setattr(v, "mapFromGlobal", lambda p: QPointF(-5, 5).toPoint())
    w.set_orbit_centre()  # nothing under the pointer: about the middle again
    assert v.pivot is None
    w.set_nav(orbit_at_pointer=True)
    v.camera.look_at_plane((0, 0, 0), (0, -1, 0), (1, 0, 0), 100)
    before = v.camera.project(hit[None], 800, 600)[0]
    _drag(v, Qt.RightButton, NO, (300, 300), (360, 330))
    assert v.camera.project(hit[None], 800, 600)[0] == pytest.approx(before, abs=1e-6)
    assert v.pivot is None and v._drag_pivot is None


def test_wheel_zooms_at_the_pointer(w):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QWheelEvent
    v = w.view
    v.camera.look_at_plane((0, 0, 0), (0, 0, 1), (1, 0, 0), 100)

    def wheel(x, y, dy):
        p = QPointF(x, y)
        v.wheelEvent(QWheelEvent(p, p, QPoint(), QPoint(0, dy), Qt.NoButton, NO, Qt.NoScrollPhase, False))
    spot = v._wheel_point(600, 150)
    before = v.camera.project(np.asarray(spot)[None], 800, 600)[0]
    wheel(600, 150, 120)
    assert v.camera.dist == pytest.approx(90)
    assert v.camera.project(np.asarray(spot)[None], 800, 600)[0] == pytest.approx(before, abs=1e-6)
    w.set_nav(zoom_at_pointer=False, reverse_wheel=True)
    target = v.camera.target.copy()
    wheel(600, 150, 120)
    assert v.camera.dist == pytest.approx(100) and v.camera.target == pytest.approx(target)
