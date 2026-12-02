"""Offset face: picked faces (flat or curved) move out or in, the faces around them following."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

from test_shell import BOX, _faces, _window, add, box, cylinder, top


def holed():
    """A 40 x 30 x 10 plate with a 3-radius hole through it at (20, 15)."""
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    sk.add_circle(sk.add_point(20, 15), 3)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    doc.rebuild(0)
    assert doc.part.volume == pytest.approx(12000 - math.pi * 90)
    return doc


def bore(f):
    return f.geom_type.name == "CYLINDER"


def test_a_flat_face_out_and_in():
    doc = box()
    f = add(doc, "offset_face", 5.0, top)
    assert not doc.errors and doc.part.volume == pytest.approx(40 * 30 * 25)
    assert f.label() == "Offset face +5 mm x1"
    f.value, f.version = -5.0, 1
    doc.rebuild(0)
    assert doc.part.volume == pytest.approx(40 * 30 * 15) and f.label() == "Offset face -5 mm x1"


def test_a_hole_grows_and_shrinks():
    doc = holed()
    f = add(doc, "offset_face", -1.0, bore)  # in: into the material, the hole grows to radius 4
    assert not doc.errors and doc.part.volume == pytest.approx(12000 - math.pi * 160, rel=1e-6)
    f.value, f.version = 1.0, 1  # out: toward the hole's axis, radius 2
    doc.rebuild(0)
    assert doc.part.volume == pytest.approx(12000 - math.pi * 40, rel=1e-6)


def test_slanted_neighbours_stretch_to_follow():
    doc = box()
    doc.features.append(Feature("chamfer", value=3.0, edges=[tuple(e.center()) for e in doc.part.edges()
                                                             if abs(e.center().Z - 20) < 1e-6]))
    doc.rebuild(0)
    assert not doc.errors
    before = doc.part.volume
    add(doc, "offset_face", 4.0, top)  # the top lifts; the chamfers stretch up with it
    assert not doc.errors and doc.part.bounding_box().max.Z == pytest.approx(24)
    def band(t):  # volume from 3 below the old top up to t above that, the sides leaning in at 45°
        return 1200 * t - 70 * t ** 2 + 4 * t ** 3 / 3
    assert doc.part.volume == pytest.approx(before - band(3) + band(7))
    assert len(doc.part.faces()) == 10  # still a chamfered box, no slab on top


def test_too_far_in_and_following_the_face():
    doc = box()
    f = add(doc, "offset_face", -25.0, top)  # through the bottom
    assert "can't move that face in by 25 mm" in doc.errors[2]
    f.value, f.version = 2.0, 1
    doc.rebuild(0)
    sk = doc.features[0].sketch
    for p in sk.points:
        if p[0] == 40:
            p[0] = 60.0  # the box widens: the step finds its face again
    sk.version += 1
    doc.rebuild(0)
    assert not doc.errors and doc.part.volume == pytest.approx(60 * 30 * 22)
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    r = Builder().rebuild(again.to_dict())
    apply_result(again, r)
    assert not r["errors"] and Feature.from_dict(f.to_dict()).kind == "offset_face"


def test_other_bodies_are_left_alone():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 10, 10)
    sk.add_rect(30, 0, 40, 10)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    doc.rebuild(0)
    add(doc, "offset_face", 3.0, lambda f: top(f) and f.center().X < 20)
    assert sorted(round(s.volume, 6) for s in doc.part.solids()) == [1000, 1300]


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_offset_face_in_the_settings_bar(qapp, monkeypatch):
    w = _window(monkeypatch, box())
    w.view.sel_faces = _faces(w, top)
    w._update_regions()
    assert "⇱ Offset" in {a.text() for a in w.quick.more_menu.actions()}
    w.offset_faces()
    bar = w.tool_bar
    assert bar.active and w.doc.part.volume == pytest.approx(BOX + 40 * 30)  # 1 mm out, previewed
    bar.fields["value"].setText("-4")
    assert w.doc.part.volume == pytest.approx(BOX - 40 * 30 * 4)
    bar.fields["value"].setText("0")
    assert "can't be 0" in (w._session.get("error") or "") or w.doc.part.volume == pytest.approx(BOX - 4800)
    bar.fields["value"].setText("-4")
    bar.finish()
    assert w.doc.features[2].label() == "Offset face -4 mm x1"
    w.edit_feature(w.features.item(2))
    assert w.tool_bar.fields["value"].value() == -4
    w.tool_bar.fields["value"].setText("6")
    w.cancel()
    assert w.doc.features[2].value == -4 and w.doc.part.volume == pytest.approx(BOX - 4800)
    w.undo()
    assert len(w.doc.features) == 2


def test_curved_faces_offer_it_and_nothing_picked_is_refused(qapp, monkeypatch):
    w = _window(monkeypatch, cylinder())
    w.view.sel_faces = _faces(w, bore)
    w._update_regions()
    assert w.quick.labels()[:3] == ["◫ Shell", "⇡ Thicken", "⇱ Offset"]
    w.offset_faces()
    w.tool_bar.finish()
    assert w.doc.errors == {} and w.doc.part.volume == pytest.approx(math.pi * 11 ** 2 * 20, rel=1e-4)
    w.view.sel_faces = set()
    n = len(w.doc.features)
    w.offset_faces()
    assert len(w.doc.features) == n and not w.tool_bar.active
