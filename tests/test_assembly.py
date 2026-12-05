"""Assemblies: components (other projects or parts put in as bodies of their own), joints (hinge,
slider, cylindrical, fixed) that move a body and what hangs on it, and the interference check."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Pos
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import imports, refs
from rcad.assembly import read_component
from rcad.construction import new_axis
from rcad.kernel import Document, Feature, interference
from rcad.refs import Topology, edge_signature
from rcad.sketch import Sketch, standard_plane

A = (Align.CENTER, Align.CENTER, Align.MIN)
BASE = Box(40, 40, 10, align=A)
ARM = Pos(0, 0, 10) * Box(10, 10, 50, align=A)
FORE = Pos(0, 0, 60) * Box(10, 10, 30, align=A)


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def arm_doc():
    doc = Document([comp("base", BASE), comp("arm", ARM), comp("fore", FORE)])
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc


def edge_at(doc, x, y, z):
    e = min(doc.part.edges(), key=lambda e: np.linalg.norm(np.subtract(tuple(e @ 0.5), (x, y, z))))
    return edge_signature(Topology(doc.part), e)


def body(doc, vol):
    """The body of that volume (base 16000, arm 5000, forearm 3000)."""
    return next(s for s in doc.part.solids() if abs(s.volume - vol) < 1)


def sig(doc, vol):
    return refs.body_signature(body(doc, vol))


def add(doc, f):
    doc.features.append(f)
    doc.rebuild()
    assert not doc.errors, doc.errors
    return f


def hinge(doc, child, parent, axis, angle):
    return add(doc, Feature("joint", ref_sigs=[sig(doc, child)], joint={"type": "hinge", "parent": sig(doc, parent)},
                            datum_ref=axis, angle=angle))


def centres(doc):
    return {round(s.volume): np.round(tuple(s.center()), 6) for s in doc.part.solids()}


def test_components_are_bodies_of_their_own():
    doc = arm_doc()
    assert len(doc.part.solids()) == 3  # touching, but not joined
    f = doc.features[2]
    f.offset, f.angle, f.rot_axis, f.version = (5.0, 0.0, 0.0), 90.0, "x", f.version + 1
    doc.rebuild()
    fore = body(doc, 3000).bounding_box()
    assert (fore.size.Y, fore.size.Z) == pytest.approx((30, 10)) and fore.min.X == pytest.approx(0)
    assert f.label().startswith("Component fore at 5 mm, 0 mm, 0 mm, 90 deg about X")


def test_a_chain_of_hinges_in_either_order():
    free_end_first = arm_doc()
    add(free_end_first, Feature("axis", "Elbow", datum=new_axis("edge"), ref_sigs=[edge_at(free_end_first, 0, -5, 60)]))
    hinge(free_end_first, 3000, 5000, 3, 30)
    add(free_end_first, Feature("axis", "Shoulder", datum=new_axis("edge"), ref_sigs=[edge_at(free_end_first, 0, -5, 10)]))
    hinge(free_end_first, 5000, 16000, 5, 45)

    base_first = arm_doc()
    add(base_first, Feature("axis", "Shoulder", datum=new_axis("edge"), ref_sigs=[edge_at(base_first, 0, -5, 10)]))
    hinge(base_first, 5000, 16000, 3, 45)
    arm = body(base_first, 5000)  # its top front edge, where the shoulder joint has put it
    top = max((e for e in arm.edges() if abs((e @ 1 - e @ 0).X) > 1), key=lambda e: (e @ 0.5).Z)
    same = next(g for g in base_first.part.edges() if g.wrapped.IsSame(top.wrapped))
    add(base_first, Feature("axis", "Elbow", datum=new_axis("edge"), ref_sigs=[edge_signature(Topology(base_first.part), same)]))
    hinge(base_first, 3000, 5000, 5, 30)

    a, b = centres(free_end_first), centres(base_first)
    for vol in (16000, 5000, 3000):
        assert a[vol] == pytest.approx(b[vol], abs=1e-6)
    assert a[16000] == pytest.approx((0, 0, 5))  # the base stays put
    assert not np.allclose(a[3000], (0, 0, 75))  # the forearm went with the arm, then turned at the elbow
    assert sorted(free_end_first.hangs()) == sorted(base_first.hangs())
    joint = free_end_first.features[6]
    assert joint.label() == "Joint: Hinge 45 deg on a body"
    joint.angle, joint.version = 0.0, joint.version + 1  # the shoulder back to 0: only the elbow is turned
    free_end_first.rebuild()
    c = centres(free_end_first)
    assert c[5000] == pytest.approx((0, 0, 35)) and not np.allclose(c[3000], (0, 0, 75))


def test_slider_fixed_and_what_cant_hang():
    doc = arm_doc()
    add(doc, Feature("axis", "Up", datum=new_axis("edge"), ref_sigs=[edge_at(doc, 5, 5, 35)]))  # the arm's upright edge
    add(doc, Feature("joint", ref_sigs=[sig(doc, 3000)], joint={"type": "fixed", "parent": sig(doc, 5000)}))
    f = add(doc, Feature("joint", ref_sigs=[sig(doc, 5000)], joint={"type": "slider", "parent": sig(doc, 16000)},
                         datum_ref=3, value=20.0))
    rise = centres(doc)[5000][2] - 35
    assert abs(rise) == pytest.approx(20)
    assert centres(doc)[3000][2] - 75 == pytest.approx(rise)  # fixed on the arm: it slid too
    f.joint["type"], f.angle, f.version = "cylindrical", 90.0, f.version + 1
    doc.rebuild()
    assert not doc.errors
    bad = Feature("joint", ref_sigs=[sig(doc, 16000)], joint={"type": "fixed", "parent": sig(doc, 3000)})
    doc.features.append(bad)  # the base can't hang on the forearm, which hangs on it
    doc.rebuild()
    assert "already hangs on it" in doc.errors[6]
    again = Document.from_dict(doc.to_dict())  # saved and opened
    assert again.errors == doc.errors and again.features[5].joint["type"] == "cylindrical"
    for vol in (16000, 5000, 3000):
        assert centres(again)[vol] == pytest.approx(centres(doc)[vol], abs=1e-6)


def test_interference():
    doc = arm_doc()
    assert interference(doc.part) == []  # touching isn't overlapping
    f = doc.features[1]
    f.offset, f.version = (0.0, 0.0, -4.0), f.version + 1  # the arm sunk 4 mm into the base
    doc.rebuild()
    ((i, k, v),) = interference(doc.part)
    assert v == pytest.approx(10 * 10 * 4)
    assert {round(doc.part.solids()[i].volume), round(doc.part.solids()[k].volume)} == {16000, 5000}


def test_a_project_as_a_component(tmp_path):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 10)
    other = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=5)])
    other.rebuild()
    path = str(tmp_path / "plate.rcad")
    other.save(path)
    data = read_component(path)
    assert data["format"] == "rcad" and data["bodies"] == 1 and data["path"] == path
    assert imports.unpack(data["brep"]).volume == pytest.approx(1000)
    empty = str(tmp_path / "empty.rcad")
    Document().save(empty)
    with pytest.raises(ValueError, match="no bodies"):
        read_component(empty)


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.said = said
    return win


def select_body(w, vol):
    solids = w.doc.part.solids()
    b = next(k for k, s in enumerate(solids) if abs(s.volume - vol) < 1)
    w.view.sel_faces = w._body_faces(b)


def test_inserting_updating_and_naming_components(w, tmp_path):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 10)
    other = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=5)])
    other.rebuild()
    path = str(tmp_path / "plate.rcad")
    other.save(path)
    w.doc = Document([comp("base", BASE)])
    w.rebuild()
    assert w.insert_component(path)
    bar = w.tool_bar
    assert bar.active and bar.values()["x"] == pytest.approx(20 + 10)  # beside the base, 10 mm off
    spec = w.gimbal_spec()
    assert spec["center"][0] == pytest.approx(10 + 30) and len(spec["handles"]) == 6
    w.on_gimbal_drag("z", 0.0, "start")
    w.on_gimbal_drag("z", 3.0, "move")
    assert bar.values()["z"] == pytest.approx(3)
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "component" and f.name == "plate" and not w.doc.errors
    rows = [r[0] for r in w.item_rows()["bodies"]]
    assert any(r.startswith("plate  (20 × 10 × 5") for r in rows)
    plate_note = lambda: [n for n in w.update_components() if n.startswith("plate")]
    assert plate_note() == ["plate: up to date"]
    other.features[1].value, other.features[1].version = 8.0, 1  # the part changed in its own project
    other.rebuild()
    other.save(path)
    assert plate_note() == ["plate: updated"]
    plate = max(w.doc.part.solids(), key=lambda s: s.center().X)
    assert plate.bounding_box().size.Z == pytest.approx(8)
    assert any(r.startswith("plate  (20 × 10 × 8") for r in (r[0] for r in w.item_rows()["bodies"]))
    os.remove(path)
    assert "its file is gone" in plate_note()[0]
    w.undo()
    plate = max(w.doc.part.solids(), key=lambda s: s.center().X)
    assert plate.bounding_box().size.Z == pytest.approx(5)


def test_joint_tool_and_interference_check(w):
    w.doc = arm_doc()
    w.rebuild()
    select_body(w, 5000)
    w.add_joint()
    assert w.tool_bar.active and w.tool_bar.values()["type"] == "fixed"  # no axis yet
    w.tool_bar.cancel()
    assert [f.kind for f in w.doc.features] == ["component"] * 3
    w.doc.features.append(Feature("axis", "Shoulder", datum=new_axis("edge"), ref_sigs=[edge_at(w.doc, 0, -5, 10)]))
    w.rebuild()
    select_body(w, 5000)
    w.add_joint()
    bar = w.tool_bar
    v = bar.values()
    assert v["type"] == "hinge" and v["axis"] == "ref:3" and v["parent"] == "0"  # on the base
    spec = w.gimbal_spec()
    assert [h["key"] for h in spec["handles"]] == ["jturn"]
    assert spec["center"] == pytest.approx((0, -5, 10))
    w.on_gimbal_drag("jturn", 0.0, "start")
    w.on_gimbal_drag("jturn", 20.4, "move")
    assert bar.values()["angle"] == pytest.approx(20)
    bar.set_values({"type": "cylindrical", "slide": 2.0})
    assert [h["key"] for h in w.gimbal_spec()["handles"]] == ["jturn", "jslide"]
    bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "joint" and f.joint["type"] == "cylindrical" and f.angle == 20 and f.value == 2
    assert not w.doc.errors
    w.edit_feature(w.features.item(len(w.doc.features) - 1))
    assert w.tool_bar.values()["angle"] == pytest.approx(20)
    w.tool_bar.cancel()
    found = w.check_interference()
    if found:  # (turned about the front edge one way, the arm swings into the base)
        assert "overlap" in w.said[-1] and w.view.sel_faces
    f.angle, f.version = -f.angle, f.version + 1
    w.rebuild()
    assert bool(w.check_interference()) != bool(found)
