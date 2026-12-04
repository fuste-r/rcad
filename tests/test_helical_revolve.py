"""Revolve with travel along the axis: a pitch per turn, so angles past 360° make springs, coils
and threads; the profile can't cross the axis or be taller than the pitch."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def spring(angle=1080.0, pitch=5.0, r=1.0, cx=10.0, **kw):
    """A circle of radius r, cx out from the V axis on the XZ plane (V is world Z), coiled round it."""
    sk = Sketch(standard_plane("XZ"))
    sk.add_circle(sk.add_point(cx, 0), r)
    doc = Document([Feature("sketch", "S", sketch=sk),
                    Feature("revolve", sketch_ref=0, value=angle, axis="v", pitch=pitch, **kw)])
    doc.rebuild()
    return doc


def _coil_volume(turns, r=1.0, cx=10.0):
    """The profile stays in a plane through the axis as it travels: its area times the way round."""
    return math.pi * r * r * turns * 2 * math.pi * cx


@pytest.mark.parametrize("angle, pitch, lo, hi", [(1080, 5, -1, 16), (540, 3, -1, 5.5), (1080, -5, -16, 1)])
def test_a_spring_rises_by_the_pitch_each_turn(angle, pitch, lo, hi):
    doc = spring(angle, pitch)
    assert not doc.errors and len(doc.part.solids()) == 1 and doc.part.is_valid
    assert doc.part.volume == pytest.approx(_coil_volume(angle / 360), rel=1e-3)
    box = doc.part.bounding_box()
    assert (box.min.Z, box.max.Z) == pytest.approx((lo, hi), abs=1e-3)


def _centre(doc):
    return np.asarray(tuple(doc.part.center()))


def test_it_turns_the_same_way_as_a_plain_revolve():
    plain, coiled = spring(90, 0), spring(90, 4)
    assert np.sign(_centre(plain)[:2]) == pytest.approx(np.sign(_centre(coiled)[:2]))
    plain, coiled = spring(-90, 0), spring(-90, 4)
    assert np.sign(_centre(plain)[:2]) == pytest.approx(np.sign(_centre(coiled)[:2]))
    assert _centre(coiled)[2] > 0.5  # a quarter turn up: a quarter of the pitch


def test_what_it_refuses():
    assert "more than 360" in spring(400, 0).errors[1] or "between 0 and 360" in spring(400, 0).errors[1]
    assert "run into each other" in spring(1080, 1.5).errors[1]  # 2 mm tall, 1.5 mm apart
    assert "between 0 and 36000" in spring(40000, 5).errors[1]
    assert "crosses the axis" in spring(720, 5, r=1, cx=0.5).errors[1]


def test_a_thread_cut_into_a_rod_and_the_file():
    sk = Sketch(standard_plane("XY"))
    sk.add_circle(sk.add_point(0, 0), 6)
    groove = Sketch(standard_plane("XZ"))
    a, b, c = (groove.add_point(*q) for q in [(5, 2), (7, 1.2), (7, 2.8)])
    for p, q in [(a, b), (b, c), (c, a)]:
        groove.add_line(p, q)
    doc = Document([Feature("sketch", "Rod", sketch=sk), Feature("extrude", sketch_ref=0, value=20),
                    Feature("sketch", "Groove", sketch=groove),
                    Feature("revolve", sketch_ref=2, value=360 * 4, axis="v", pitch=2.5, cut=True)])
    doc.rebuild()
    assert not doc.errors and len(doc.part.solids()) == 1
    rod = math.pi * 36 * 20
    assert 0 < rod - doc.part.volume < 0.2 * rod
    again = Document.from_dict(doc.to_dict())
    again.rebuild()
    assert again.features[-1].pitch == 2.5 and again.part.volume == pytest.approx(doc.part.volume, rel=1e-6)
    assert "pitch" not in Feature("revolve").to_dict()
    assert "pitch 2.5 mm" in doc.features[-1].label()


def test_the_bar(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.plane_combo.setCurrentText("XZ")
    w.new_sketch()
    w.sketch.add_circle(w.sketch.add_point(10, 0), 1)
    w.sketch.solve()
    w.finish_sketch()
    w.revolve()
    bar = w.tool_bar
    bar.fields["pitch"].setText("5")
    bar.fields["angle"].setText("720")
    bar.finish()
    f = w.doc.features[-1]
    assert (f.value, f.pitch) == (720, 5) and not w.doc.errors
    assert w.doc.part.volume == pytest.approx(_coil_volume(2), rel=1e-3)
