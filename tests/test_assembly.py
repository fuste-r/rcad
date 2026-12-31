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
    monkeypatch.setattr(win.picks, "tell", lambda title, text, wrong=True: said.append(text))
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


def test_limits_text():
    from rcad.assembly import limits_text, parse_limits
    assert parse_limits("") == (None, None) and parse_limits("-90 to 90") == (-90, 90)
    assert parse_limits("0..45") == (0, 45) and parse_limits("to 50") == (None, 50) and parse_limits("10 to") == (10, None)
    with pytest.raises(ValueError):
        parse_limits("90 to -90")
    with pytest.raises(ValueError):
        parse_limits("wide")
    assert limits_text(-90.0, 90.0) == "-90 to 90" and limits_text(None, None) == ""


def test_a_hinge_stops_at_its_limits():
    doc = arm_doc()
    add(doc, Feature("axis", "Shoulder", datum=new_axis("edge"), ref_sigs=[edge_at(doc, 0, -5, 10)]))
    f = hinge(doc, 5000, 16000, 3, 20)
    f.joint.update(lo_angle=-30.0, hi_angle=30.0)
    f.angle, f.version = 45.0, f.version + 1
    doc.rebuild()
    assert "past its limits (-30 to 30)" in doc.errors[4]
    f.angle, f.version = 30.0, f.version + 1
    doc.rebuild()
    assert not doc.errors


def mated(doc, facing="against", gap=0.0):
    """The forearm's bottom face put onto the base's top face."""
    t = Topology(doc.part)
    fore = body(doc, 3000)
    bottom = min(fore.faces(), key=lambda g: g.center().Z)
    top = max(body(doc, 16000).faces(), key=lambda g: g.center().Z)
    return add(doc, Feature("joint", ref_sigs=[refs.body_signature(fore), refs.face_signature(t, bottom),
                                               refs.face_signature(t, top)],
                            joint={"type": "mate", "facing": facing}, value=gap))


def test_mates_face_to_face_and_flush():
    doc = Document([comp("base", BASE), comp("fore", Pos(50, 0, 30) * Box(10, 10, 30, align=A))])
    doc.rebuild()
    f = mated(doc, gap=2.0)
    fore = body(doc, 3000).bounding_box()
    assert (fore.min.Z, fore.max.Z) == pytest.approx((12, 42))  # on the base's top, 2 mm up
    assert (fore.min.X, fore.max.X) == pytest.approx((45, 55))  # where it was across the face
    assert f.label() == "Joint: Mate face to face 2 mm apart on a body" and doc.hangs() == [(1, 0)]
    f.joint["facing"], f.value, f.version = "flush", 0.0, f.version + 1  # its face up, level with the top
    doc.rebuild()
    fore = body(doc, 3000).bounding_box()
    assert (fore.min.Z, fore.max.Z) == pytest.approx((-20, 10))
    f.joint["facing"], f.angle, f.version = "against", 90.0, f.version + 1
    doc.rebuild()
    assert not doc.errors and body(doc, 3000).bounding_box().min.Z == pytest.approx(10)
    bad = Feature("joint", ref_sigs=[sig(doc, 3000), f.ref_sigs[2], f.ref_sigs[1]], joint={"type": "mate"})
    doc.features.append(bad)  # its "own" face is on the other body
    doc.rebuild()
    assert "isn't on the body that moves" in doc.errors[3]


@pytest.mark.parametrize("parent_first", [True, False])
def test_a_mated_body_moves_with_what_it_is_on(parent_first):
    doc = Document([comp("base", BASE), comp("fore", Pos(50, 0, 30) * Box(10, 10, 30, align=A))])
    doc.rebuild()
    add(doc, Feature("axis", "Turntable", datum=new_axis("edge"), ref_sigs=[edge_at(doc, 20, 20, 5)]))  # upright
    if parent_first:
        add(doc, Feature("joint", ref_sigs=[sig(doc, 16000)], joint={"type": "hinge"}, datum_ref=2, angle=90.0))
        mated(doc)
    else:
        mated(doc)
        add(doc, Feature("joint", ref_sigs=[sig(doc, 16000)], joint={"type": "hinge"}, datum_ref=2, angle=90.0))
    base, fore = body(doc, 16000), body(doc, 3000)
    assert fore.bounding_box().min.Z == pytest.approx(10)
    # the forearm turned with the base about the upright at (20, 20): from x 50 to the other side
    assert np.linalg.norm(np.subtract(tuple(fore.center())[:2], (20, 20))) == pytest.approx(np.hypot(30, 20))
    assert not np.allclose(tuple(fore.center())[:2], (50, 0))


def test_mate_tool_limits_and_exploding(w):
    w.doc = Document([comp("base", BASE), comp("fore", Pos(50, 0, 30) * Box(10, 10, 30, align=A))])
    w.rebuild()
    m = w.doc.mesh
    shapes = m._face_shapes
    bottom = min((k for k in range(len(shapes)) if m.face_body[k] == 1), key=lambda k: shapes[k].center().Z)
    top = max((k for k in range(len(shapes)) if m.face_body[k] == 0), key=lambda k: shapes[k].center().Z)
    w.view.sel_faces = {bottom, top}
    w.mate_faces()
    bar = w.tool_bar
    assert bar.active and bar.values()["facing"] == "against"
    bar.set_values({"gap": 1.0})
    bar.finish()
    f = w.doc.features[-1]
    assert f.joint["type"] == "mate" and not w.doc.errors
    assert body(w.doc, 3000).bounding_box().min.Z == pytest.approx(11)
    w.edit_feature(w.features.item(len(w.doc.features) - 1))
    w.tool_bar.set_values({"which": "1"})  # the base moves instead: up to the forearm, 1 mm under it
    w.tool_bar.finish()
    assert not w.doc.errors and body(w.doc, 3000).bounding_box().min.Z == pytest.approx(30)
    assert body(w.doc, 16000).bounding_box().max.Z == pytest.approx(29)
    # exploding: display only, the same faces to pick
    faces = len(w.doc.mesh.faces)
    w.explode()
    w.tool_bar.set_values({"spread": 1.0})
    assert w.exploded == 1.0 and len(w.view.mesh.faces) == faces and w.view.mesh is not w.doc.mesh
    w.tool_bar.finish()
    lo = w.view.mesh.verts.min(axis=0)
    assert lo[2] < w.doc.mesh.verts.min(axis=0)[2] - 1  # spread out
    w.view.sel_faces.clear()
    w.cancel()  # Esc with nothing selected puts it back together
    assert w.exploded == 0.0 and w.view.mesh is w.doc.mesh


def test_dragging_a_joint_stops_at_its_limits(w):
    w.doc = arm_doc()
    w.doc.features.append(Feature("axis", "Shoulder", datum=new_axis("edge"), ref_sigs=[edge_at(w.doc, 0, -5, 10)]))
    w.rebuild()
    select_body(w, 5000)
    w.add_joint()
    bar = w.tool_bar
    bar.set_values({"turns": "-15 to 15"})
    w.on_gimbal_drag("jturn", 0.0, "start")
    w.on_gimbal_drag("jturn", 40.0, "move")
    assert bar.values()["angle"] == pytest.approx(15)
    bar.set_values({"turns": "nonsense"})
    assert "Turns" in (bar.error_text() if hasattr(bar, "error_text") else w._session["error"])
    bar.set_values({"turns": "-15 to 15"})
    bar.finish()
    f = w.doc.features[-1]
    assert (f.joint["lo_angle"], f.joint["hi_angle"]) == (-15, 15) and f.angle == 15 and not w.doc.errors


def test_an_exploded_view_along_one_way_is_kept_with_the_project(tmp_path):
    from rcad.kernel import exploded_shape, exploded_solids
    doc = arm_doc()
    before = centres(doc)
    moved = {round(s.volume): np.round(tuple(s.center()), 6) for s in exploded_solids(doc.part, 1.0, "z")}
    for vol, c in before.items():  # only up and down
        assert moved[vol][:2] == pytest.approx(c[:2])
    # base, arm, forearm in order up Z: the arm (in the middle) stays, the others a step of the
    # tallest (the arm, 50) out from it
    assert moved[5000][2] == pytest.approx(before[5000][2])
    assert moved[16000][2] == pytest.approx(before[16000][2] - 50) and moved[3000][2] == pytest.approx(before[3000][2] + 50)
    assert exploded_shape(doc.part, 0.0) is doc.part
    # a pin in its hole: their middles are close, yet along Z it comes right out
    pinned = plate_and_pin()
    add(pinned, Feature("joint", ref_sigs=[refs.body_signature(pin(pinned)), round_face(pinned, 60, 10),
                                           round_face(pinned, 0, 0)], joint={"type": "mate", "on": "axis"}))
    apart = sorted(exploded_solids(pinned.part, 0.5, "z"), key=lambda s: s.volume)
    assert apart[0].bounding_box().min.Z > apart[1].bounding_box().max.Z  # the pin above the plate
    doc.exploded, doc.explode_along = 0.5, "z"
    path = str(tmp_path / "arm.rcad")
    doc.save(path)
    again = Document.load(path)
    assert (again.exploded, again.explode_along) == (0.5, "z")
    assert "exploded" not in Document().to_dict()  # (not written when it isn't exploded)
    bad = {**doc.to_dict(), "exploded": {"spread": "lots", "along": "sideways"}}
    odd = Document.from_dict(bad, rebuild=False)
    assert (odd.exploded, odd.explode_along) == (0.0, "out")


def test_exploding_is_saved_opened_kept_by_undo_and_drawn_on_a_sheet(w, tmp_path):
    w.doc = arm_doc()
    w.rebuild()
    w.explode()
    w.tool_bar.set_values({"spread": 1.0, "along": "z"})
    w.tool_bar.finish()
    assert (w.doc.exploded, w.doc.explode_along) == (1.0, "z") and w.dirty
    tall = np.ptp(w.view.mesh.verts[:, 2])
    assert tall > np.ptp(w.doc.mesh.verts[:, 2]) + 10
    assert np.ptp(w.view.mesh.verts[:, 0]) == pytest.approx(np.ptp(w.doc.mesh.verts[:, 0]))
    # a step and its undo leave the exploded view as it is
    w._push_undo()
    w.doc.features[2].offset = (5.0, 0.0, 0.0)
    w.doc.features[2].version += 1
    w.rebuild()
    w.undo()
    assert w.doc.exploded == 1.0 and np.ptp(w.view.mesh.verts[:, 2]) == pytest.approx(tall)
    # saved and opened again: still exploded
    path = str(tmp_path / "arm.rcad")
    w.doc.save(path)
    w._load(Document.load(path), path)
    assert w.exploded == 1.0 and np.ptp(w.view.mesh.verts[:, 2]) == pytest.approx(tall)
    # a drawing sheet can show it
    dlg = w.open_drawing()
    plain = dlg.shape.bounding_box().size.Z
    dlg.exploded.setChecked(True)
    assert w.doc.drawings and w.doc.drawings[0]["exploded"] is True
    assert dlg.shape.bounding_box().size.Z == pytest.approx(tall, abs=0.5) and tall > plain + 10
    assert "isn't exploded" not in dlg.status.text()
    dlg.close()
    # put back together: the sheet says so and draws it together
    w.view.sel_faces.clear()
    w.cancel()
    assert w.doc.exploded == 0.0
    dlg = w.open_drawing()
    assert dlg.exploded.isChecked() and "isn't exploded" in dlg.status.text()
    assert dlg.shape.bounding_box().size.Z == pytest.approx(plain)
    dlg.close()


def plate_and_pin():
    from build123d import Cylinder
    plate = BASE - Cylinder(5, 10, align=A)
    pin = Pos(60, 10, 5) * Cylinder(4.9, 30, align=A)  # standing beside it, partly up
    doc = Document([comp("plate", plate), comp("pin", pin)])
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc


def round_face(doc, x, y):
    f = min((g for g in doc.part.faces() if g.geom_type.name == "CYLINDER"),
            key=lambda g: np.linalg.norm(np.subtract(tuple(g.center())[:2], (x, y))))
    return refs.face_signature(Topology(doc.part), f)


def circle_at(doc, x, y, z):
    e = min((g for g in doc.part.edges() if g.geom_type.name == "CIRCLE"),
            key=lambda g: np.linalg.norm(np.subtract(tuple(g.arc_center), (x, y, z))))
    return edge_signature(Topology(doc.part), e)


def pin(doc):
    return next(s for s in doc.part.solids() if s.volume < 3000)


def test_a_pin_in_a_hole_by_their_round_faces_and_by_their_rims():
    doc = plate_and_pin()
    f = add(doc, Feature("joint", ref_sigs=[refs.body_signature(pin(doc)), round_face(doc, 60, 10),
                                            round_face(doc, 0, 0)],
                         joint={"type": "mate", "on": "axis", "facing": "same"}))
    box = pin(doc).bounding_box()  # on the hole's axis; as high as it was
    assert (box.center().X, box.center().Y) == pytest.approx((0, 0), abs=1e-6)
    assert (box.min.Z, box.max.Z) == pytest.approx((5, 35))
    assert f.label().startswith("Joint: Mate on an axis")
    f.value, f.version = 3.0, f.version + 1  # slid along the axis
    doc.rebuild()
    assert pin(doc).bounding_box().min.Z == pytest.approx(8)
    # by the rims: the pin's bottom circle on the hole's top one, then 10 mm down into it
    doc = plate_and_pin()
    f = add(doc, Feature("joint", ref_sigs=[refs.body_signature(pin(doc)), circle_at(doc, 60, 10, 5),
                                            circle_at(doc, 0, 0, 10)],
                         joint={"type": "mate", "on": "axis", "facing": "same"}))
    assert pin(doc).bounding_box().min.Z == pytest.approx(10)
    f.value, f.version = -10.0, f.version + 1
    doc.rebuild()
    box = pin(doc).bounding_box()
    assert (box.center().X, box.center().Y, box.min.Z) == pytest.approx((0, 0, 0), abs=1e-6)
    # turned round: it points down from the rim instead
    f.value, f.joint["facing"], f.version = 0.0, "opposite", f.version + 1
    doc.rebuild()
    box = pin(doc).bounding_box()
    assert (box.min.Z, box.max.Z) == pytest.approx((-20, 10))
    # the pin goes with the plate when the plate is moved after
    plate = next(s for s in doc.part.solids() if s.volume > 3000)
    doc.features[0].offset, doc.features[0].version = (0.0, 0.0, 7.0), doc.features[0].version + 1
    doc.rebuild()
    assert not doc.errors and pin(doc).bounding_box().max.Z == pytest.approx(17)
    assert plate.volume > 3000


def test_an_axis_mate_needs_round_or_straight_things_on_two_bodies():
    doc = plate_and_pin()
    top = refs.face_signature(Topology(doc.part), max(doc.part.faces(), key=lambda g: g.center().Z))
    doc.features.append(Feature("joint", ref_sigs=[refs.body_signature(pin(doc)), top, round_face(doc, 0, 0)],
                                joint={"type": "mate", "on": "axis"}))
    doc.rebuild()
    assert 1 in doc.errors or 2 in doc.errors
    msg = doc.errors.get(2, "")
    assert "round" in msg or "isn't on the body" in msg


def test_the_mate_tool_lines_up_a_pin_and_a_hole(w):
    w.doc = plate_and_pin()
    w.rebuild()
    m = w.doc.mesh
    shapes = m._face_shapes
    round_faces = [k for k in range(len(shapes)) if shapes[k].geom_type.name == "CYLINDER"]
    w.view.sel_faces = set(round_faces)
    assert w.mate_kind() == "axis"
    labels = [label for label, _f, _t in w._quick_spec()[3]]
    assert "⧉ Mate" in labels
    w.mate()
    bar = w.tool_bar
    assert bar.active and bar.values()["facing"] in ("same", "opposite")
    bar.finish()
    f = w.doc.features[-1]
    assert f.joint["on"] == "axis" and not w.doc.errors
    box = pin(w.doc).bounding_box()
    assert (box.center().X, box.center().Y) == pytest.approx((0, 0), abs=1e-6)
    # edit it: slide it 2 along
    w.edit_feature(w.features.item(len(w.doc.features) - 1))
    w.tool_bar.set_values({"gap": 2.0})
    w.tool_bar.finish()
    assert not w.doc.errors and abs(pin(w.doc).bounding_box().min.Z - 5) == pytest.approx(2)
    # two rims picked as edges
    w.doc = plate_and_pin()
    w.rebuild()
    m = w.doc.mesh
    rims = [k for k, e in enumerate(m._edge_shapes) if e.geom_type.name == "CIRCLE"
            and (np.allclose(tuple(e.arc_center), (0, 0, 10), atol=1e-6)
                 or np.allclose(tuple(e.arc_center), (60, 10, 5), atol=1e-6))]
    assert len(rims) == 2
    w.view.sel_faces.clear()
    w.view.sel_edges = set(rims)
    labels = [label for label, _f, _t in w._quick_spec()[3]]
    assert "⧉ Mate" in labels
    w.mate()
    w.tool_bar.finish()
    assert not w.doc.errors and pin(w.doc).bounding_box().min.Z == pytest.approx(10)
    # two flat faces still make a face mate; a flat face and a round one make nothing
    w.view.sel_edges.clear()
    flat = next(k for k in range(len(m._face_shapes)) if m._face_shapes[k].geom_type.name == "PLANE")
    w.view.sel_faces = {flat, next(k for k in range(len(m._face_shapes))
                                   if m._face_shapes[k].geom_type.name == "CYLINDER" and m.face_body[k] != m.face_body[flat])}
    assert w.mate_kind() is None


def test_the_assembly_is_an_object_of_its_own(w):
    from rcad.assembly import Assembly
    assert isinstance(w.assembly, Assembly) and w.assembly.win is w
    assert not any(c.__name__ == "AssemblyMixin" for c in type(w).__mro__)
    w.doc = arm_doc()
    w.rebuild()
    assert w.body_names() == w.assembly.body_names() and len(w.body_names()) == 3
    w.exploded = 0.5  # (the window's exploded view is the project's)
    assert w.doc.exploded == 0.5 and w.assembly.exploded == 0.5
    assert w.unexplode() and w.exploded == 0.0
