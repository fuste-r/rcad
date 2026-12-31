import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

T = math.tan(math.radians(10))


def circle(r):
    return lambda s: s.add_circle(s.add_point(0, 0), r)


def frustum(a, b, h):
    """Volume of a square frustum, sides a (bottom) and b (top)."""
    return h / 3 * (a * a + b * b + a * b)


def cone(r, s, h):
    return math.pi * h / 3 * (r * r + s * s + r * s)


def block(taper, value=10.0, draw=lambda s: s.add_rect(0, 0, 10, 10)):
    s = Sketch(standard_plane("XY"))
    draw(s)
    doc = Document([Feature("sketch", "S", sketch=s), Feature("extrude", sketch_ref=0, value=value, taper=taper)])
    doc.rebuild(0)
    return doc


def test_a_taper_leans_the_sides_in_or_out():
    doc = block(10)
    assert doc.errors == {} and doc.part.volume == pytest.approx(frustum(10, 10 - 20 * T, 10))
    assert doc.part.bounding_box().max.Z == pytest.approx(10)
    assert doc.features[1].label() == "Extrude (10 mm, taper 10°) of #0"
    out = block(-10)
    assert out.part.volume == pytest.approx(frustum(10, 10 + 20 * T, 10))
    down = block(10, value=-10)  # the other way: still narrower at the far end
    assert down.part.volume == pytest.approx(frustum(10, 10 - 20 * T, 10))
    assert down.part.bounding_box().min.Z == pytest.approx(-10)
    round_one = block(10, draw=circle(5))
    assert round_one.part.volume == pytest.approx(cone(5, 5 - 10 * T, 10), rel=1e-4)


def test_a_hole_in_the_profile_drafts_the_same_way_as_the_walls():
    def plate_with_hole(s):
        s.add_rect(-10, -10, 10, 10)
        s.add_circle(s.add_point(0, 0), 4)
    doc = block(10, value=5, draw=plate_with_hole)
    assert doc.errors == {}
    # the outside narrows as it goes up, the hole widens: both release the same way from a mould
    assert doc.part.volume == pytest.approx(frustum(20, 20 - 10 * T, 5) - cone(4, 4 + 5 * T, 5), rel=1e-4)


def test_too_steep_a_taper_fails_on_the_step_and_says_why():
    doc = block(30)  # a 10 mm square closes to a point 8.66 mm up
    assert doc.errors == {1: "the taper is too steep: the sides meet before the far end (10 mm)"}
    doc = block(30, draw=circle(5))
    assert "too steep" in doc.errors[1]
    assert block(85).errors == {1: "the taper must be between -80° and 80°"}
    assert block(26).errors == {}  # just short of closing: fine


def test_the_taper_is_saved_and_the_worker_builds_it(tmp_path):
    doc = block(10)
    assert "taper" in doc.features[1].to_dict() and "taper" not in block(0).features[1].to_dict()
    p = tmp_path / "t.rcad"
    doc.save(str(p))
    loaded = Document.load(str(p))
    assert loaded.features[1].taper == 10 and loaded.part.volume == pytest.approx(doc.part.volume)
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    apply_result(again, Builder().rebuild(again.to_dict()))
    assert again.part.volume == pytest.approx(doc.part.volume)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_extrude_bar_previews_a_taper(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.new_sketch()
    w.sketch.add_rect(0, 0, 10, 10)
    w.sketch.solve()
    w.finish_sketch()
    w.extrude()
    bar, f = w.tool_bar, w.doc.features[-1]
    bar.fields["taper"].setText("10")
    assert f.taper == pytest.approx(10) and w.doc.part.volume == pytest.approx(frustum(10, 10 - 20 * T, 10))
    bar.fields["taper"].setText("30")  # too steep
    assert not bar.tick.isEnabled() and "too steep" in w.doc.errors[1]  # the bar says why; ✓ is off
    bar.fields["taper"].setText("10")
    bar.finish()
    assert w.features.item(1).text() == "Extrude auto · 10 mm, taper 10° · from Sketch 1"
    w.edit_feature(w.features.item(1))
    assert bar.values()["taper"] == pytest.approx(10)
    bar.cancel()
