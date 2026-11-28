import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from build123d import Align, Box
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import holes
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane

BLOCK = 40 * 30 * 10
TOP = (0.0, 0.0, 1.0)


def plate(x0=0.0):
    """A 40 x 30 x 10 block (from x0 to 40), its sketch points 0-3 counter-clockwise from (x0, 0)."""
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(x0, 0, 40, 30)
    return Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])


def drill(doc, at=(10.0, 8.0, 10.0), **settings):
    h = holes.new_hole(settings.pop("size", "M3"), settings.pop("type", "plain"))
    h.update(settings)
    doc.features.append(Feature("hole", face=(at, TOP), hole=h))
    doc.rebuild(0)
    return doc.features[-1]


def removed(doc):
    return BLOCK - doc.part.volume


# -- the cutter

def test_iso_sizes_and_the_three_kinds():
    box = Box(40, 30, 10, align=(Align.MIN,) * 3)
    r, cb, cs = 1.7, 6.5 / 2, 6.3 / 2
    for kind, expect in (("plain", math.pi * r * r * 10),
                         ("cbore", math.pi * r * r * 10 + math.pi * (cb * cb - r * r) * 3),
                         ("csink", math.pi * r * r * 10 + math.pi * (cs - r) / 3 * (cs * cs + cs * r + r * r)
                          - math.pi * r * r * (cs - r))):
        cut = holes.cutter(holes.new_hole("M3", kind), (20, 15, 10), TOP, 50)
        assert box.volume - (box - cut).volume == pytest.approx(expect, rel=1e-6), kind
    assert holes.preset("M8")["d"] == 9.0 and list(holes.ISO)[0] == "M2" and list(holes.ISO)[-1] == "M12"


def test_sizes_that_cannot_make_a_hole_are_refused():
    h = holes.new_hole("M3", "cbore")
    h["cb_d"] = 3
    with pytest.raises(ValueError, match="wider than the hole"):
        holes.check(h)
    h = holes.new_hole("M3", "cbore")
    h.update(through=False, depth=2)
    with pytest.raises(ValueError, match="shallower"):
        holes.check(h)


# -- the feature

def test_a_through_hole_and_a_blind_one():
    doc = plate()
    drill(doc)
    assert doc.errors == {} and removed(doc) == pytest.approx(math.pi * 1.7 ** 2 * 10)
    doc = plate()
    drill(doc, through=False, depth=4)
    assert removed(doc) == pytest.approx(math.pi * 1.7 ** 2 * 4)


def test_it_is_measured_from_the_nearest_edges_and_follows_them():
    doc = plate()
    f = drill(doc)
    assert sorted(round(r["dist"], 6) for r in f.hole["from"]) == [8, 10]  # front edge, left edge
    sk = doc.features[0].sketch
    sk.points[0][0] = sk.points[3][0] = -10.0  # the block grows to the left
    sk.version += 1
    doc.rebuild()
    assert doc.errors == {} and f.face[0] == pytest.approx((0, 8, 10))  # still 10 from the left edge
    for r in f.hole["from"]:  # a typed distance moves it
        if round(r["dist"]) == 8:
            r["dist"] = 20.0
    f.version += 1
    doc.rebuild()
    assert f.face[0] == pytest.approx((0, 20, 10))


def test_a_hole_off_its_face_or_into_nothing_fails():
    doc = plate()
    f = drill(doc)
    f.hole["from"][0]["dist"] = 100.0
    f.version += 1
    doc.rebuild()
    assert "off its face" in doc.errors[2]
    doc = Document([Feature("hole", face=((0.0, 0.0, 0.0), TOP), hole=holes.new_hole())])
    doc.rebuild(0)
    assert "needs a body" in doc.errors[0]


def test_a_hole_is_saved_and_loaded():
    doc = plate()
    drill(doc, size="M5", type="csink")
    again = Document.from_dict(doc.to_dict())
    assert again.features[2].hole["size"] == "M5" and again.features[2].label() == "Hole M5 countersunk, through"
    assert again.part.volume == pytest.approx(doc.part.volume)


# -- the tool

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = plate()
    w.rebuild()
    _pick_top(w)
    return w


def _pick_top(w):
    top = next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is not None and f.normal[2] > 0.99)
    w.view.sel_faces = {top}
    w._face_click = (top, (10.0, 8.0, 10.0))


def test_the_hole_tool_in_the_settings_bar(qapp, monkeypatch):
    w = _window(monkeypatch)
    w._update_regions()
    assert "⊚ Hole" in [a.text() for a in w.quick.more_menu.actions()]
    w.hole()
    bar = w.tool_bar
    assert bar.active and removed(w.doc) == pytest.approx(math.pi * 1.7 ** 2 * 10)  # previewed at once
    assert sorted(round(bar.fields[k].value(), 6) for k in ("from0", "from1")) == [8, 10]
    bar._set_choice("size", "M6")
    bar._changed()
    assert bar.fields["d"].value() == 6.6 and bar.fields["head_d"].value() == 11.0  # its standard sizes
    bar._set_choice("type", "cbore")
    bar._changed()
    assert removed(w.doc) == pytest.approx(math.pi * 3.3 ** 2 * 10 + math.pi * (5.5 ** 2 - 3.3 ** 2) * 6)
    bar.fields["head_depth"].setText("2")
    bar.finish()
    f = w.doc.features[2]
    assert f.hole["cb_depth"] == 2 and w._last_hole == ("M6", "cbore")
    assert w.features.item(2).text() == "2: Hole M6 counterbored, through"


def test_cancel_and_edit(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.hole()
    w.cancel()
    assert len(w.doc.features) == 2 and w.doc.part.volume == pytest.approx(BLOCK)
    _pick_top(w)
    w.hole()
    w.tool_bar.finish()
    w.edit_feature(w.features.item(2))
    w.tool_bar.fields["d"].setText("5")
    assert removed(w.doc) == pytest.approx(math.pi * 2.5 ** 2 * 10)
    w.cancel()  # the edit is undone, sizes and all
    assert w.doc.features[2].hole["d"] == 3.4 and removed(w.doc) == pytest.approx(math.pi * 1.7 ** 2 * 10)


def test_only_the_settings_that_apply_are_shown(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.hole()
    bar = w.tool_bar

    def shown():
        return {k for k in ("depth", "head_d", "head_depth") if bar.fields[k].isVisibleTo(bar)}
    assert shown() == set()  # plain, through
    bar._set_choice("type", "cbore")
    bar._changed()
    assert shown() == {"head_d", "head_depth"}
    bar._set_choice("type", "csink")
    bar._set_choice("end", "depth")
    bar._changed()
    assert shown() == {"head_d", "depth"}
    w.cancel()
