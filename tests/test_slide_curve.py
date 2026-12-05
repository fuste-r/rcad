"""Slide face (a boss's top or a pocket's floor moves across its plane with what it bounds) and
Curve face (a flat face becomes a dome or a barrel)."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature, face_frame
from rcad.refs import Topology, face_signature
from rcad.sketch import Sketch, SketchPlane, standard_plane


def plate(boss: bool = True, slanted: bool = False):
    """A 60 x 40 x 10 plate with a 10 x 10 boss 6 high on top (or a pocket 4 deep) at x, y 10..20."""
    a = Sketch(standard_plane("XY"))
    a.add_rect(0, 0, 60, 40)
    b = Sketch(SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1)))
    b.add_rect(10, 10, 20, 20)
    doc = Document([Feature("sketch", "A", sketch=a), Feature("extrude", sketch_ref=0, value=10),
                    Feature("sketch", "B", sketch=b),
                    Feature("extrude", sketch_ref=2, value=6 if boss else -4, cut=not boss,
                            taper=10.0 if slanted else 0.0)])
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc


def top_of(z):
    return lambda fs: next(f for f in fs if f.normal_at(f.center()).Z > 0.9 and abs(f.center().Z - z) < 1e-6
                           and abs(f.center().X - 15) < 1e-6)


def plate_top(fs):
    return next(f for f in fs if f.normal_at(f.center()).Z > 0.9 and abs(f.center().Z - 10) < 1e-6)


def sig(doc, pick):
    return face_signature(Topology(doc.part), pick(doc.part.faces()))


def add(doc, f):
    doc.features.append(f)
    doc.rebuild()
    return f


def test_face_frame_is_fixed_by_the_plane():
    u, v = face_frame((0, 0, 1))
    assert tuple(u) == pytest.approx((1, 0, 0)) and tuple(v) == pytest.approx((0, 1, 0))
    u, v = face_frame((1, 0, 0))
    assert tuple(u) == pytest.approx((0, 1, 0)) and tuple(v) == pytest.approx((0, 0, 1))


def test_a_boss_slides_with_its_top():
    doc = plate()
    f = add(doc, Feature("slide_face", ref_sigs=[sig(doc, top_of(16))], offset=(20.0, 5.0, 0.0)))
    assert not doc.errors, doc.errors
    assert doc.part.volume == pytest.approx(60 * 40 * 10 + 600)
    top = max(doc.part.faces(), key=lambda q: q.center().Z)
    assert (top.center().X, top.center().Y, top.center().Z) == pytest.approx((35, 20, 16))
    assert f.label() == "Slide face 20 mm, 5 mm"
    again = Document.from_dict(doc.to_dict())  # saved and opened, and edited: it follows its face
    assert not again.errors and again.part.volume == pytest.approx(doc.part.volume)
    f.offset, f.version = (-5.0, 0.0, 0.0), f.version + 1
    doc.rebuild()
    top = max(doc.part.faces(), key=lambda q: q.center().Z)
    assert top.center().X == pytest.approx(10) and not doc.errors


def test_a_pocket_slides_with_its_floor():
    doc = plate(boss=False)
    add(doc, Feature("slide_face", ref_sigs=[sig(doc, top_of(6))], offset=(0.0, 12.0, 0.0)))
    assert not doc.errors, doc.errors
    assert doc.part.volume == pytest.approx(60 * 40 * 10 - 400)
    floor = next(q for q in doc.part.faces() if q.normal_at(q.center()).Z > 0.9 and abs(q.center().Z - 6) < 1e-6)
    assert (floor.center().X, floor.center().Y) == pytest.approx((15, 27))


def test_what_cant_slide():
    doc = plate()
    add(doc, Feature("slide_face", ref_sigs=[sig(doc, top_of(16))], offset=(80.0, 0.0, 0.0)))
    assert "come off the body" in doc.errors[4]
    doc.features[4] = Feature("slide_face", ref_sigs=[sig(doc, top_of(16))])
    doc.rebuild()
    assert "must not be zero" in doc.errors[4]
    doc = plate(slanted=True)  # a tapered boss: its walls lean
    add(doc, Feature("slide_face", ref_sigs=[sig(doc, lambda fs: max(fs, key=lambda q: q.center().Z))],
                     offset=(5.0, 0.0, 0.0)))
    assert "square" in doc.errors[4]


def test_a_dome_out_and_in():
    doc = plate()
    r = math.hypot(30, 20)  # the plate's top: 60 x 40, so its corners are r from its middle
    R = 50.0
    f = add(doc, Feature("curve_face", ref_sigs=[sig(doc, plate_top)], value=R, axis="ball"))
    assert not doc.errors, doc.errors
    assert doc.part.bounding_box().max.Z == pytest.approx(10 + R - math.sqrt(R * R - r * r), abs=1e-3)
    assert doc.part.volume > 60 * 40 * 10 + 600
    assert f.label() == "Curve face (dome out, R 50 mm)"
    f.value, f.version = -R, f.version + 1  # 15 mm deep in the middle: through the 10 mm plate
    doc.rebuild()
    assert "cut through" in doc.errors[4]
    f.value, f.version = -80.0, f.version + 1  # 8.6 mm deep
    doc.rebuild()
    assert not doc.errors and doc.part.volume < 60 * 40 * 10 + 600
    f.value, f.version = 20.0, f.version + 1  # smaller than half the face
    doc.rebuild()
    assert "more than" in doc.errors[4]


def test_a_barrel_along_either_way():
    doc = plate(boss=False)
    R = 40.0
    f = add(doc, Feature("curve_face", ref_sigs=[sig(doc, plate_top)], value=R, axis="u"))  # lying along X
    assert not doc.errors, doc.errors
    sag = R - math.sqrt(R * R - 20 * 20)  # across Y the top is 40 wide
    assert doc.part.bounding_box().max.Z == pytest.approx(10 + sag, abs=1e-3)
    f.axis, f.version = "v", f.version + 1  # lying along Y: across X it is 60 wide, too wide for R 25
    f.value = 25.0
    doc.rebuild()
    assert "more than 30" in doc.errors[4]
    again = Document.from_dict(doc.to_dict())
    assert again.features[4].axis == "v"


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = plate()
    win.rebuild()
    return win


def mesh_face(w, pick):
    m = w.doc.mesh
    shape = pick(w.doc.part.faces())
    return next(i for i, s in enumerate(m._face_shapes) if s.wrapped.IsSame(shape.wrapped))


def test_slide_tool_and_its_arrows(w):
    w.view.sel_faces = {mesh_face(w, top_of(16))}
    w.slide_face()
    bar = w.tool_bar
    assert bar.active and bar.values()["u"] == pytest.approx(5)
    spec = w.gimbal_spec()
    assert [h["key"] for h in spec["handles"]] == ["su", "sv"]
    assert spec["center"][0] == pytest.approx(20)  # the face's middle, 5 along
    w.on_gimbal_drag("sv", 0.0, "start")
    w.on_gimbal_drag("sv", 7.04, "move")
    assert bar.values()["v"] == pytest.approx(7)
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "slide_face" and f.offset[:2] == pytest.approx((5, 7)) and not w.doc.errors
    w.edit_feature(w.features.item(len(w.doc.features) - 1))
    assert w.tool_bar.active and w.tool_bar.values()["v"] == pytest.approx(7)
    w.tool_bar.finish()


def test_curve_tool(w):
    w.view.sel_faces = {mesh_face(w, plate_top)}
    w.curve_face()
    bar = w.tool_bar
    assert bar.active and bar.values()["radius"] == pytest.approx(round(math.sqrt(60 ** 2 + 40 ** 2), 1))
    bar.set_values({"shape": "u", "way": "in"})
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "curve_face" and f.axis == "u" and f.value < 0 and not w.doc.errors
    assert w.doc.part.volume < 60 * 40 * 10 + 600
