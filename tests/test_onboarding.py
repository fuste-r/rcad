"""A new project starts drawing on XY with Line picked; leaving a sketch swings to a three-quarter
view; an untouched starting sketch goes away again."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import viewcube


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    return MainWindow()


ISO = viewcube.view_for("Top-Front-Right")


def test_a_new_project_opens_drawing_on_xy(w):
    assert w.start_fresh()
    assert w.mode == "sketch" and w.tool == "line" and w.sketch.plane.normal == pytest.approx((0, 0, 1))
    assert w.view.camera.back == pytest.approx((0, 0, 1)) and w.view.camera.ortho
    assert not w.dirty and w._undo == [] and "first shape" in w.statusBar().currentMessage()
    assert not w.start_fresh()  # only once, into an empty project


def test_leaving_it_untouched_removes_it(w):
    w.start_fresh()
    w.finish_sketch()
    assert w.mode == "model" and w.doc.features == [] and not w.dirty
    assert "removed" in w.statusBar().currentMessage()


def test_drawing_keeps_it_and_the_view_swings_round(w):
    w.start_fresh()
    w.sketch.add_rect(0, 0, 20, 10)
    w.finish_sketch()
    assert len(w.doc.features) == 1 and w.dirty
    assert w.view._swing is not None
    w.view._swing_step(0.5)  # half way: between straight down and the three-quarter view
    b = w.view.camera.back
    assert 0 < float(np.dot(b, ISO[0])) < 1 and np.linalg.norm(b) == pytest.approx(1)
    w.view.finish_swing()
    assert w.view.camera.back == pytest.approx(ISO[0]) and w.view.camera.right == pytest.approx(ISO[1])
    assert w.view._swing is None


def test_no_swing_after_looking_round_and_later_sketches_stay(w):
    w.start_fresh()
    w.sketch.add_rect(0, 0, 20, 10)
    w.finish_sketch()
    w.view.finish_swing()
    w.plane_combo.setCurrentText("XZ")
    w.new_sketch()
    w.view.camera.orbit(20, 10)  # looked round: leaving doesn't move the view
    before = w.view.camera.back.copy()
    w.finish_sketch()
    assert w.view._swing is None and w.view.camera.back == pytest.approx(before)
    assert len(w.doc.features) == 2  # an empty sketch other than the starting one stays


def test_file_new_starts_fresh_too(w, monkeypatch):
    monkeypatch.setattr(w, "_confirm_discard", lambda: True)
    w.file_new()
    assert w.mode == "sketch" and w.tool == "line"
