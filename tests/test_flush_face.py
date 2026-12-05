"""Turning a face about any axis on its plane, and Flush: a flat face moved (and turned if need be)
onto another flat face's plane or a construction plane, a gap off it if asked."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.construction import new_axis, new_plane
from rcad.kernel import Document, Feature
from rcad.refs import Topology, edge_signature, face_signature
from rcad.sketch import Sketch, standard_plane


def blocks():
    """A 40 x 30 x 10 block and, apart from it, a 10 x 10 x 25 post."""
    a = Sketch(standard_plane("XY"))
    a.add_rect(0, 0, 40, 30)
    b = Sketch(standard_plane("XY"))
    b.add_rect(60, 0, 70, 10)
    doc = Document([Feature("sketch", "A", sketch=a), Feature("extrude", sketch_ref=0, value=10),
                    Feature("sketch", "B", sketch=b), Feature("extrude", sketch_ref=2, value=25, new_body=True)])
    doc.rebuild()
    return doc


def sig(doc, pick):
    return face_signature(Topology(doc.part), pick(doc.part.faces()))


def block_top(fs):
    return max((f for f in fs if f.center().X < 50), key=lambda f: f.center().Z)


def post_top(fs):
    return max(fs, key=lambda f: f.center().Z)


def add(doc, f):
    doc.features.append(f)
    doc.rebuild()
    assert not doc.errors, doc.errors
    return f


def test_flush_with_a_parallel_face_and_a_gap():
    doc = blocks()
    f = add(doc, Feature("flush_face", ref_sigs=[sig(doc, block_top), sig(doc, post_top)]))
    block = min(doc.part.solids(), key=lambda s: s.center().X)
    assert block.bounding_box().max.Z == pytest.approx(25) and block.volume == pytest.approx(40 * 30 * 25)
    f.value, f.version = -5.0, f.version + 1  # 5 mm under it
    doc.rebuild()
    block = min(doc.part.solids(), key=lambda s: s.center().X)
    assert block.bounding_box().max.Z == pytest.approx(20)
    assert f.label().startswith("Flush face with a face")


def edge_sig(doc, x, y, z):
    """The straight edge whose middle is at (x, y, z)."""
    topo = Topology(doc.part)
    e = min(doc.part.edges(), key=lambda e: (e @ 0.5 - __import__("build123d").Vector(x, y, z)).length)
    return edge_signature(topo, e)


def test_flush_turns_the_face_onto_a_slanted_plane():
    doc = blocks()
    plane = new_plane("angle", "XY")  # through the block's bottom front edge, leaning 10° about it
    plane["angle"] = 10.0
    add(doc, Feature("plane", "Slope", datum=plane, ref_sigs=[edge_sig(doc, 20, 0, 0)]))
    at = doc.features[4].datum["at"]
    f = add(doc, Feature("flush_face", ref_sigs=[sig(doc, block_top)], datum_ref=4, value=12.0))
    top = max((g for g in doc.part.faces() if g.center().X < 50), key=lambda g: g.center().Z)
    n = top.normal_at(top.center())
    assert abs(float(np.dot([n.X, n.Y, n.Z], at["normal"]))) == pytest.approx(1, abs=1e-6)  # lies on it…
    gap = float(np.dot(np.subtract(tuple(top.center()), at["origin"]), at["normal"]))
    assert abs(gap) == pytest.approx(12, abs=1e-6)  # …12 mm off
    assert "plane #4" in f.label()


def test_flush_errors():
    doc = blocks()
    side = sig(doc, lambda fs: max((g for g in fs if g.center().X < 50), key=lambda g: g.center().X))
    doc.features.append(Feature("flush_face", ref_sigs=[sig(doc, block_top), side]))
    doc.rebuild()
    assert "square" in doc.errors[4]
    doc.features[-1] = Feature("flush_face", ref_sigs=[sig(doc, block_top), sig(doc, block_top)])
    doc.rebuild()
    assert "already" in doc.errors[4]


def test_tilt_about_a_construction_axis_on_the_face():
    doc = blocks()
    add(doc, Feature("axis", "Front top", datum=new_axis("edge"), ref_sigs=[edge_sig(doc, 20, 0, 10)]))
    f = add(doc, Feature("tilt_face", value=10.0, ref_sigs=[sig(doc, block_top)], datum_ref=4))
    block = min(doc.part.solids(), key=lambda s: s.center().X)
    rise = 30 * math.tan(math.radians(10))  # the back edge goes up
    assert block.bounding_box().max.Z == pytest.approx(10 + rise, abs=1e-6)
    assert block.volume == pytest.approx(40 * 30 * 10 + 0.5 * 30 * rise * 40, rel=1e-6)
    assert "about axis #4" in f.label()



def test_turn_a_face_about_an_axis_off_its_plane():
    """About the block's bottom front edge (X, at y = z = 0): the top's plane turns 10° about it."""
    doc = blocks()
    add(doc, Feature("axis", "Low", datum=new_axis("edge"), ref_sigs=[edge_sig(doc, 20, 0, 0)]))
    add(doc, Feature("tilt_face", value=10.0, ref_sigs=[sig(doc, block_top)], datum_ref=4))
    t = math.radians(10) * float(doc.features[4].datum["at"]["dir"][0])  # (right-handed about the axis's direction)
    n2 = np.array([0, -math.sin(t), math.cos(t)])  # (0, 0, 1) turned about X
    q = np.array([20, 15 * math.cos(t) - 10 * math.sin(t), 15 * math.sin(t) + 10 * math.cos(t)])
    top = max((g for g in doc.part.faces() if g.center().X < 50), key=lambda g: g.center().Z)
    n = top.normal_at(top.center())
    assert np.dot([n.X, n.Y, n.Z], n2) == pytest.approx(1, abs=1e-6)
    assert float(np.dot(np.subtract(tuple(top.center()), q), n2)) == pytest.approx(0, abs=1e-6)
    upright = Feature("axis", "Up", datum=new_axis("edge"), ref_sigs=[edge_sig(doc, 0, 0, 5)])
    doc.features[4] = upright  # square to the top: nothing to turn
    doc.rebuild()
    assert "square" in doc.errors[5]


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = blocks()
    win.rebuild()
    return win


def mesh_face(w, pick):
    m = w.doc.mesh
    shape = pick(w.doc.part.faces())
    return next(i for i, s in enumerate(m._face_shapes) if s.wrapped.IsSame(shape.wrapped))


def test_flush_tool_with_two_faces(w):
    w.view.sel_faces = {mesh_face(w, block_top), mesh_face(w, post_top)}
    w.flush_face()
    bar = w.tool_bar
    assert bar.active
    block = min(w.doc.part.solids(), key=lambda s: s.center().X)
    moved = block.bounding_box().max.Z
    assert moved == pytest.approx(25) or min(w.doc.part.solids(), key=lambda s: s.center().X).volume == pytest.approx(12000)
    if moved != pytest.approx(25):  # the post's top was taken as the one to move: switch
        bar.set_values({"which": "1"})
    block = min(w.doc.part.solids(), key=lambda s: s.center().X)
    assert block.bounding_box().max.Z == pytest.approx(25)
    bar.set_values({"gap": 2.0})
    bar.finish()
    block = min(w.doc.part.solids(), key=lambda s: s.center().X)
    assert block.bounding_box().max.Z == pytest.approx(27)
    assert w.doc.features[-1].kind == "flush_face"


def test_tilt_tool_offers_axes_on_the_face(w):
    w.doc.features.append(Feature("axis", "Front top", datum=new_axis("edge"), ref_sigs=[edge_sig(w.doc, 20, 0, 10)]))
    w.doc.features.append(Feature("axis", "Low", datum=new_axis("edge"), ref_sigs=[edge_sig(w.doc, 20, 0, 0)]))
    w.doc.features.append(Feature("axis", "Up", datum=new_axis("edge"), ref_sigs=[edge_sig(w.doc, 0, 0, 5)]))
    w.rebuild()
    w.view.sel_faces = {mesh_face(w, block_top)}
    w.tilt_face()
    bar = w.tool_bar
    options = dict(bar.choices["pivot"][1].options)
    assert "ref:4" in options and options["ref:4"] == "Front top"
    assert options["ref:5"] == "Low (off the face)" and "ref:6" not in options  # (the upright is square to it)
    bar.set_values({"pivot": "ref:4", "angle": 10.0})
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "tilt_face" and f.datum_ref == 4 and not w.doc.errors
