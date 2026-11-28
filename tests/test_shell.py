import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import refs
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane

BOX = 40 * 30 * 20


def box():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=20)])
    doc.rebuild(0)
    return doc


def cylinder():
    sk = Sketch(standard_plane("XY"))
    sk.add_circle(sk.add_point(0, 0), 10)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=20)])
    doc.rebuild(0)
    return doc


def sigs(doc, pick):
    topo = refs.Topology(doc.part)
    return [refs.face_signature(topo, f) for f in doc.part.faces() if pick(f)]


def top(f):
    return f.geom_type.name == "PLANE" and f.normal_at().Z > 0.99


def add(doc, kind, value, pick):
    doc.features.append(Feature(kind, value=value, ref_sigs=sigs(doc, pick)))
    doc.rebuild()
    return doc.features[-1]


def test_shell_inside_and_outside():
    doc = box()
    add(doc, "shell", 2, top)  # an open-top box with 2 mm walls, the same outside size
    assert doc.errors == {} and doc.part.volume == pytest.approx(BOX - 36 * 26 * 18)
    bb = doc.part.bounding_box()
    assert (bb.max.X - bb.min.X, bb.max.Z - bb.min.Z) == pytest.approx((40, 20))
    doc = box()
    add(doc, "shell", -2, top)  # walls grown outside: the old shape is the space inside
    assert doc.part.volume == pytest.approx(44 * 34 * 22 - BOX)
    assert doc.features[-1].label() == "Shell 2 mm outside, 1 open face(s)"


def test_two_open_faces_and_walls_too_thick():
    doc = box()
    add(doc, "shell", 2, lambda f: f.geom_type.name == "PLANE" and abs(f.normal_at().Z) > 0.99)  # top and bottom
    assert doc.part.volume == pytest.approx(BOX - 36 * 26 * 20)  # a tube
    doc = box()
    add(doc, "shell", 16, top)
    assert "too thick" in doc.errors[2] or "can't shell" in doc.errors[2]


def test_the_shell_follows_its_face_when_the_box_grows():
    doc = box()
    add(doc, "shell", 2, top)
    doc.features[1].value = 30
    doc.features[1].version += 1
    doc.rebuild()
    assert doc.errors == {} and doc.part.volume == pytest.approx(40 * 30 * 30 - 36 * 26 * 28)


def test_thicken_a_flat_face_and_a_curved_one():
    doc = box()
    add(doc, "thicken", 3, top)
    assert doc.part.volume == pytest.approx(40 * 30 * 23)
    doc = box()
    add(doc, "thicken", -3, top)  # inward cuts
    assert doc.part.volume == pytest.approx(40 * 30 * 17)
    doc = cylinder()
    f = add(doc, "thicken", 2, lambda f: f.geom_type.name == "CYLINDER")
    assert doc.errors == {} and doc.part.volume == pytest.approx(math.pi * 12 ** 2 * 20, rel=1e-4)
    assert f.label() == "Thicken out 2 mm x1"
    doc.features[1].value = 25  # taller: the curved face is found again
    doc.features[1].version += 1
    doc.rebuild()
    assert doc.errors == {} and doc.part.volume == pytest.approx(math.pi * 12 ** 2 * 25, rel=1e-4)


def test_shell_and_thicken_are_saved():
    doc = box()
    add(doc, "shell", 2, top)
    again = Document.from_dict(doc.to_dict())
    assert again.errors == {} and again.part.volume == pytest.approx(doc.part.volume)


# -- the tools

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch, doc):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = doc
    w.rebuild()
    return w


def _faces(w, pick):
    m = w.doc.mesh
    return {i for i, f in enumerate(m._face_shapes) if pick(f)}


def test_shell_in_the_settings_bar(qapp, monkeypatch):
    w = _window(monkeypatch, box())
    w.view.sel_faces = _faces(w, top)
    w._update_regions()
    assert {"◫ Shell", "⇡ Thicken"} <= {a.text() for a in w.quick.more_menu.actions()}
    w.shell()
    assert w.tool_bar.active and w.doc.part.volume == pytest.approx(BOX - 36 * 26 * 18)  # previewed
    w.tool_bar.fields["t"].setText("3")
    w.tool_bar._set_choice("side", "out")
    w.tool_bar._changed()
    assert w.doc.part.volume == pytest.approx(46 * 36 * 23 - BOX)
    w.tool_bar.finish()
    assert w.doc.features[2].value == -3 and w._last_shell == 3
    w.edit_feature(w.features.item(2))
    assert w.tool_bar.choices["side"][1].current == "out" and w.tool_bar.fields["t"].value() == 3
    w.cancel()
    assert w.doc.features[2].value == -3


def test_curved_faces_offer_shell_and_thicken(qapp, monkeypatch):
    w = _window(monkeypatch, cylinder())
    w.view.sel_faces = _faces(w, lambda f: f.geom_type.name == "CYLINDER")
    w._update_regions()
    assert w.quick.labels()[:2] == ["◫ Shell", "⇡ Thicken"]
    w.thicken()
    w.tool_bar.finish()
    assert w.doc.errors == {} and w.doc.part.volume == pytest.approx(math.pi * 12 ** 2 * 20, rel=1e-4)
    w.cancel()
