"""The operation of a dragged extrude comes from the drag: on a flat face of the model, out adds and in
cuts; on a plane of its own, up makes a new body and down cuts. Add · Cut · New body beside the size
changes it, and a click on the regions' arrow extrudes by the last distance."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane, standard_plane


def block_doc():
    doc = Document()
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 20)
    doc.features = [Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)]
    doc.rebuild(0)
    return doc


def _square_on(doc, origin, normal=(0, 0, 1), at=(5, 5)):
    sk = Sketch(SketchPlane(origin, (1, 0, 0), normal))
    sk.add_rect(at[0], at[1], at[0] + 5, at[1] + 5)
    doc.features.append(Feature("sketch", "T", sketch=sk))
    return len(doc.features) - 1, [[at[0] + 2.5, at[1] + 2.5]]


@pytest.mark.parametrize("origin, at, up, down", [
    ((0, 0, 10), (5, 5), "add", "cut"),  # on the top face: out adds, in cuts
    ((0, 0, 0), (5, 5), "cut", "add"),  # on the bottom face (it faces down): up goes in
    ((0, 0, 5), (5, 5), "new", "cut"),  # a plane through the middle: up is a new body, down cuts
    ((0, 0, 0), (30, 0), "new", "new"),  # beside the block: nothing to cut
])
def test_the_operation_from_the_drag(origin, at, up, down):
    doc = block_doc()
    i, profiles = _square_on(doc, origin, at=at)
    assert (doc.drag_operation(i, 4.0, profiles), doc.drag_operation(i, -4.0, profiles)) == (up, down)


def test_with_no_model_it_just_adds():
    doc = Document()
    i, profiles = _square_on(doc, (0, 0, 0))
    assert doc.drag_operation(i, 4.0, profiles) == doc.drag_operation(i, -4.0, profiles) == "add"


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = block_doc()
    win.refresh()
    return win


def _target(w, i, profiles):
    sk = w.doc.features[i].sketch
    c = np.asarray(sk.plane.to3d(*profiles[0]), float)
    return {"sketch": i, "profiles": profiles, "center": c, "normal": np.asarray(sk.plane.normal, float),
            "segments": [], "corners": []}


def test_drag_on_the_top_face_then_change_it(w):
    i, profiles = _square_on(w.doc, (0, 0, 10))
    w.refresh()
    v = w.view
    v._value_post = {"kind": "extrude", "base": np.zeros(3), "dir": np.array([0, 0, 1.0]), "value": -3.0}
    w.on_region_extrude(-3.0, _target(w, i, profiles))  # dragged into the block: a pocket
    f = w.doc.features[-1]
    assert f.cut and not f.auto and v.extrude_op == "cut" and not w.doc.errors
    assert w.doc.part.volume == pytest.approx(20 * 20 * 10 - 5 * 5 * 3)
    assert "cut from the model" in w.statusBar().currentMessage()
    v.op_buttons.buttons["new"].click()  # rather a body of its own
    assert f.new_body and not f.cut and v.extrude_op == "new" and len(w.doc.part.solids()) == 2
    w.undo()
    assert w.doc.features[-1].cut


def test_the_buttons_follow_the_size_box(w):
    i, profiles = _square_on(w.doc, (0, 0, 10))
    w.refresh()
    v = w.view
    v._value_post = {"kind": "extrude", "base": np.array([7.5, 7.5, 10]), "dir": np.array([0, 0, 1.0]), "value": 4.0}
    w.on_region_extrude(4.0, _target(w, i, profiles))
    v._sync_value_box()
    assert v.op_buttons.isVisibleTo(v) and v.op_buttons.buttons["add"].isChecked()
    assert v.op_buttons.y() > v.value_box.y()
    v.dismiss_value_box()
    assert not v.op_buttons.isVisibleTo(v) and v.extrude_op is None


def test_the_first_body_shows_no_buttons(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    i, profiles = _square_on(w.doc, (0, 0, 0))
    w.refresh()
    w.on_region_extrude(4.0, _target(w, i, profiles))
    assert w.view.extrude_op is None and len(w.doc.part.solids()) == 1


def test_a_click_on_the_arrow_uses_the_last_distance(w):
    i, profiles = _square_on(w.doc, (0, 0, 10))
    w.refresh()
    w._last_extrude = 6.0
    clicks = []
    w.view.clicked.connect(lambda *a: clicks.append(a))
    target = _target(w, i, profiles)
    w.view._extrude_state = {"region": target, "on_arrow": True, "center": target["center"],
                             "normal": target["normal"], "start_screen": (500, 350)}
    w.view._press = (QPoint(500, 350).toPointF(), Qt.LeftButton, Qt.NoModifier)
    w.view._dragged = False
    QTest.mouseRelease(w.view, Qt.LeftButton, Qt.NoModifier, QPoint(500, 350))
    f = w.doc.features[-1]
    assert f.kind == "extrude" and f.value == pytest.approx(6) and not f.cut and clicks == []
    assert w.doc.part.volume == pytest.approx(20 * 20 * 10 + 5 * 5 * 6)
    assert w.view._value_post is not None and w.view._value_post["value"] == pytest.approx(6)
