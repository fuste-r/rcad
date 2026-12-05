"""Gimbals: arrows and rings on the model for the Move tool (bodies, with Copy) and a ring for
Tilt face (a flat face turned about one of its edges)."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import gimbal
from rcad.kernel import Document, Feature
from rcad.refs import Topology, face_signature
from rcad.sketch import Sketch, standard_plane

TILT = 0.5 * 10 * 10 * math.tan(math.radians(10)) * 30  # a 10 x 30 side leaned 10° about its bottom edge


def block():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    doc.rebuild()
    return doc


def side(doc):
    return max(doc.part.faces(), key=lambda f: f.center().X)  # the x = 40 side


def tilt(doc, angle, near=(40, 15, 0)):
    f = Feature("tilt_face", value=angle, ref_sigs=[face_signature(Topology(doc.part), side(doc))], edges=[near])
    doc.features.append(f)
    doc.rebuild()
    return f


@pytest.mark.parametrize("angle,change", [(10, TILT), (-10, -TILT)])
def test_tilt_leans_a_face_out_or_in(angle, change):
    doc = block()
    tilt(doc, angle)
    assert not doc.errors, doc.errors
    assert doc.part.volume == pytest.approx(12000 + change, rel=1e-6)
    top = max(doc.part.faces(), key=lambda f: f.center().Z)
    assert top.bounding_box().max.X == pytest.approx(40 + 10 * math.tan(math.radians(angle)), abs=1e-6)


def test_tilt_about_the_top_edge():
    doc = block()
    tilt(doc, 10, near=(40, 15, 10))  # the bottom moves out instead
    bottom = min(doc.part.faces(), key=lambda f: f.center().Z)
    assert bottom.bounding_box().max.X == pytest.approx(40 + 10 * math.tan(math.radians(10)), abs=1e-6)
    assert doc.part.volume == pytest.approx(12000 + TILT, rel=1e-6)


def test_tilt_errors_and_round_trip(tmp_path):
    doc = block()
    f = tilt(doc, 0)
    assert "zero" in doc.errors[2]
    f.value, f.version = 95, f.version + 1
    doc.rebuild()
    assert "89" in doc.errors[2]
    f.value, f.version = 10, f.version + 1
    doc.rebuild()
    assert not doc.errors and f.label() == "Tilt face out 10 deg"
    doc.save(str(tmp_path / "t.rcad"))
    again = Document.load(str(tmp_path / "t.rcad"))
    assert not again.errors and again.part.volume == pytest.approx(doc.part.volume)


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = block()
    win.rebuild()
    win.view.frame_all()
    return win


def test_move_shows_a_gimbal_and_its_handles_set_the_bar(w):
    from rcad.refs import body_signature
    w._move_session(Feature("move", ref_sigs=[body_signature(w.doc.part.solids()[0])]), "Move", new=True)
    spec = w.gimbal_spec()
    assert spec is not None and np.allclose(spec["center"], (20, 15, 5))
    assert {h["key"] for h in spec["handles"]} == {"x", "y", "z", "rx", "ry", "rz"}

    w.on_gimbal_drag("x", 0.0, "start")  # drag the X arrow 12.34 mm: it snaps to the step
    w.on_gimbal_drag("x", 12.34, "move")
    assert w.tool_bar.values()["x"] == pytest.approx(12.3)
    assert w.doc.part.bounding_box().min.X == pytest.approx(12.3)
    assert np.allclose(w.gimbal_spec()["center"], (32.3, 15, 5))  # it follows the body
    w.on_gimbal_drag("x", 0.0, "end")

    w.on_gimbal_drag("rz", 0.0, "start")  # a ring turns about its axis
    w.on_gimbal_drag("rz", 90.4, "move")
    v = w.tool_bar.values()
    assert v["rot_axis"] == "z" and v["angle"] == pytest.approx(90)
    bb = w.doc.part.bounding_box()
    assert (bb.max.X - bb.min.X, bb.max.Y - bb.min.Y) == pytest.approx((30, 40))
    w.on_gimbal_drag("rz", 0.0, "end")

    w.tool_bar.set_values({"x": 60.0, "copy": "copy"})  # Copy keeps the original too
    assert len(w.doc.part.solids()) == 2
    w.tool_bar.finish()
    assert w.gimbal_spec() is None  # put away with the tool


def test_picking_and_dragging_handles_on_screen(w):
    from rcad.refs import body_signature
    w._move_session(Feature("move", ref_sigs=[body_signature(w.doc.part.solids()[0])]), "Move", new=True)
    v, spec = w.view, w.gimbal_spec()
    arrow = next(h for h in spec["handles"] if h["key"] == "z")
    base, tip = v.camera.project(gimbal.handle_points(v, spec, arrow), v.width(), v.height())
    assert gimbal.pick(v, *tip) == "z"
    assert gimbal.pick(v, 3, 3) is None
    up = np.asarray(spec["center"]) + (0, 0, 7.5)  # drag from the tip to 7.5 mm up the axis
    to = v.camera.project(np.array([up]), v.width(), v.height())[0]
    length = gimbal.SIZE_PX / v._px_per_world(spec["center"])
    assert gimbal.drag_amount(v, spec, "z", tuple(tip), tuple(to)) == pytest.approx(7.5 - length, abs=1e-6)


def test_tilt_face_tool_and_its_ring(w):
    m = w.doc.mesh
    w.view.sel_faces = {next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[0] > 0.9)}
    w.tilt_face()
    bar = w.tool_bar
    assert bar.active and bar.values()["angle"] == pytest.approx(5)
    spec = w.gimbal_spec()
    assert spec is not None and spec["handles"][0]["kind"] == "ring"
    edge_mid = spec["center"]
    assert edge_mid[0] == pytest.approx(40)
    w.on_gimbal_drag("tilt", 0.0, "start")
    w.on_gimbal_drag("tilt", 5.2, "move")
    assert bar.values()["angle"] == pytest.approx(10)
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "tilt_face" and f.value == pytest.approx(10) and not w.doc.errors
    assert w.doc.part.volume > 12000  # leaned out
