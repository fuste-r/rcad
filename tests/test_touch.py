"""Touch, touchpad and pen: pinch zooms at the fingers, two fingers pan and roll, a touchpad's own
gestures zoom and roll, and holding a finger or pen still is a right-click."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QNativeGestureEvent, QPointingDevice
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import touch


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.view.camera.look_at_plane((0, 0, 0), (0, 0, 1), (1, 0, 0), 200)
    return win


def test_pinch_zooms_at_the_fingers_pans_and_rolls(w):
    v, cam = w.view, w.view.camera
    v.pinch(2.0, (500, 350))  # fingers twice as far apart: twice as close
    assert cam.dist == pytest.approx(100, rel=1e-6)
    v.pinch(0.5, (500, 350))
    assert cam.dist == pytest.approx(200, rel=1e-6)
    before = cam.target.copy()
    v.pinch(1.0, (500, 350), moved=(50, 0))  # both fingers to the right: the model follows them
    assert cam.target[0] < before[0]
    up = cam.up.copy()
    v.pinch(1.0, (500, 350), turned=90)
    assert abs(float(np.dot(cam.up, up))) < 1e-6  # rolled a quarter turn


def test_touchpad_native_gestures(w):
    v, cam = w.view, w.view.camera
    dev = QPointingDevice.primaryPointingDevice()
    e = QNativeGestureEvent(Qt.ZoomNativeGesture, dev, 2, QPointF(500, 350), QPointF(500, 350),
                            QPointF(500, 350), 1.0, QPointF(0, 0))  # +100%
    assert v.event(e) is True
    assert cam.dist == pytest.approx(100, rel=1e-6)
    e = QNativeGestureEvent(Qt.RotateNativeGesture, dev, 2, QPointF(500, 350), QPointF(500, 350),
                            QPointF(500, 350), 90.0, QPointF(0, 0))
    up = cam.up.copy()
    v.event(e)
    assert abs(float(np.dot(cam.up, up))) < 1e-6


def test_long_press_is_a_right_click(w, monkeypatch):
    got = []
    w.view.clicked.connect(lambda x, y, b, m: got.append((round(x), round(y), b)))
    w.view.long_press(300, 200)
    assert got == [(300, 200, Qt.RightButton)] and w.view._press is None


def test_only_fingers_and_pens_hold_for_a_right_click(w):
    v = w.view
    mouse = QMouseEvent(QEvent.MouseButtonPress, QPointF(300, 200), QPointF(300, 200), Qt.LeftButton,
                        Qt.LeftButton, Qt.NoModifier)
    assert not touch.from_touch_or_pen(mouse)
    v.mousePressEvent(mouse)
    assert not v._long_timer.isActive()  # a mouse: no long press
    v.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, QPointF(300, 200), QPointF(300, 200), Qt.LeftButton,
                                    Qt.NoButton, Qt.NoModifier))
    monkeypatch_dev = type("E", (), {"device": lambda self: type("D", (), {"type": lambda s: touch.QInputDevice.DeviceType.TouchScreen})(),
                                     "button": lambda self: Qt.LeftButton,
                                     "position": lambda self: QPointF(300, 200),
                                     "modifiers": lambda self: Qt.NoModifier})()
    assert touch.from_touch_or_pen(monkeypatch_dev)
    v._arm_long_press(monkeypatch_dev)
    assert v._long_timer.isActive()
    v._long_press_moved(330, 200)  # it moved: a drag, not a hold
    assert not v._long_timer.isActive() and v._long_at is None
