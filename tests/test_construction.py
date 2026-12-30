import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import construction, patterns, refs
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

from test_holes import drill, plate

PLATE = 40 * 30 * 10
HOLE = math.pi * 1.7 ** 2 * 10  # an M3 clearance hole through the plate


def built(doc):
    doc.rebuild(0)
    return doc


def face(doc, normal):
    return next(f for f in doc.part.faces() if f.geom_type.name == "PLANE"
                and np.allclose(refs._vec(f.normal_at()), normal, atol=1e-6))


def edge_at(doc, mid):
    return min(doc.part.edges(), key=lambda e: np.linalg.norm(refs._vec(e @ 0.5) - np.asarray(mid, float)))


def sig(doc, shape):
    topo = refs.Topology(doc.part)
    return (refs.face_signature if shape.__class__.__name__ == "Face" else refs.edge_signature)(topo, shape)


def add(doc, kind, d, *shapes, **kw):
    doc.features.append(Feature(kind, kind.title(), datum=d, ref_sigs=[sig(doc, s) for s in shapes], **kw))
    doc.rebuild(0)
    return doc.features[-1]


def at(f):
    return {k: np.round(v, 6).tolist() for k, v in f.datum["at"].items()}


def sketch_on(doc, plane_step, *rect):
    s = Sketch(standard_plane("XY"))
    s.add_rect(*rect)
    doc.features.append(Feature("sketch", "On plane", sketch=s, datum_ref=plane_step))
    return len(doc.features) - 1


# -- planes

def test_a_plane_offset_from_a_face_follows_it_and_carries_its_sketch():
    doc = built(plate())
    p = add(doc, "plane", construction.new_plane("offset", "face"), face(doc, (0, 0, 1)))
    assert at(p) == {"origin": [20, 15, 20], "xdir": [1, 0, 0], "normal": [0, 0, 1]}
    k = sketch_on(doc, 2, 0, 0, 5, 5)
    doc.features.append(Feature("extrude", sketch_ref=k, value=2))
    doc.rebuild(0)
    assert doc.errors == {} and doc.part.bounding_box().max.Z == pytest.approx(22)
    doc.features[1].value = 4  # a thinner plate: the plane (and the block on it) come down with its top
    doc.features[1].version += 1
    doc.rebuild()
    assert doc.features[k].sketch.plane.origin[2] == pytest.approx(14)
    assert doc.part.bounding_box().max.Z == pytest.approx(16)


def test_offset_from_a_world_plane_or_another_plane_step():
    doc = built(plate())
    a = add(doc, "plane", dict(construction.new_plane("offset", "XZ"), dist=5))
    assert at(a)["origin"] == [0, -5, 0] and at(a)["normal"] == [0, -1, 0]
    b = add(doc, "plane", dict(construction.new_plane("offset", "step"), dist=-20), datum_ref=2)
    assert at(b)["origin"] == [0, 15, 0]  # 20 back along its base's normal (-Y)
    b.datum["flip"] = True
    doc.rebuild(0)
    assert at(b)["normal"] == [0, 1, 0] and at(b)["origin"] == [0, 15, 0]


def test_midway_between_two_faces_or_halving_the_angle_where_they_meet():
    doc = built(plate())
    mid = add(doc, "plane", construction.new_plane("mid"), face(doc, (0, 0, 1)), face(doc, (0, 0, -1)))
    assert at(mid)["origin"][2] == 5 and abs(at(mid)["normal"][2]) == 1
    corner = add(doc, "plane", construction.new_plane("mid"), face(doc, (1, 0, 0)), face(doc, (0, 1, 0)))
    n, o = np.asarray(at(corner)["normal"]), np.asarray(at(corner)["origin"])
    assert np.allclose(abs(n), [math.sqrt(0.5), math.sqrt(0.5), 0])
    assert float(n @ (np.array([40, 30, 0]) - o)) == pytest.approx(0)  # through the corner edge


def test_a_plane_turned_about_an_edge():
    doc = built(plate())
    front_top = edge_at(doc, (20, 0, 10))
    p = add(doc, "plane", dict(construction.new_plane("angle", "face"), angle=90), face(doc, (0, 0, 1)), front_top)
    assert at(p) == {"origin": [20, 0, 10], "xdir": [1, 0, 0], "normal": [0, -1, 0]}
    p.datum["angle"] = 45
    doc.rebuild(0)
    assert np.allclose(at(p)["normal"], [0, -math.sqrt(0.5), math.sqrt(0.5)])
    side = edge_at(doc, (0, 0, 5))  # vertical: it doesn't lie along XY
    add(doc, "plane", construction.new_plane("angle", "XY"), side)
    assert "doesn't lie along" in doc.errors[3]


# -- axes

def test_axes_from_round_edges_and_faces_straight_edges_and_two_faces():
    doc = plate()
    drill(doc, at=(10.0, 10.0, 10.0))
    drill(doc, at=(30.0, 20.0, 10.0))
    wall = next(f for f in doc.part.faces() if f.geom_type.name == "CYLINDER" and f.center().X < 20)
    rims = sorted((e for e in doc.part.edges() if e.geom_type.name == "CIRCLE" and (e @ 0).Z > 9),
                  key=lambda e: (e @ 0).X)
    a = add(doc, "axis", construction.new_axis("round"), wall)
    assert at(a)["point"][:2] == [10, 10] and abs(at(a)["dir"][2]) == 1
    b = add(doc, "axis", construction.new_axis("round"), rims[1])
    assert at(b)["point"] == [30, 20, 10]
    c = add(doc, "axis", construction.new_axis("centres"), *rims)
    assert at(c)["point"] == [20, 15, 10] and np.allclose(at(c)["dir"], np.array([20, 10, 0]) / math.sqrt(500))
    d = add(doc, "axis", construction.new_axis("edge"), edge_at(doc, (20, 0, 10)))
    assert at(d) == {"point": [20, 0, 10], "dir": [1, 0, 0]}
    e = add(doc, "axis", construction.new_axis("faces"), face(doc, (0, 0, 1)), face(doc, (1, 0, 0)))
    assert at(e)["point"][0] == 40 and at(e)["point"][2] == 10 and abs(at(e)["dir"][1]) == 1
    add(doc, "axis", construction.new_axis("faces"), face(doc, (0, 0, 1)), face(doc, (0, 0, -1)))
    assert "parallel" in doc.errors[len(doc.features) - 1]


def test_a_pattern_around_and_along_an_axis_step():
    doc = plate()
    drill(doc, at=(20.0, 15.0, 10.0))  # the middle hole: its axis is the one to turn about
    drill(doc, at=(28.0, 15.0, 10.0))
    rim = next(e for e in doc.part.edges() if e.geom_type.name == "CIRCLE" and abs((e @ 0).X - 20) < 2
               and (e @ 0).Z > 9)
    add(doc, "axis", construction.new_axis("round"), rim)  # step 4
    p = patterns.new_pattern("circular")
    p.update(axis="ref", count_c=4)
    doc.features.append(Feature("pattern", section_refs=[3], pattern=p, datum_ref=4))
    doc.rebuild(0)
    assert doc.errors == {} and (PLATE - doc.part.volume) / HOLE == pytest.approx(5)
    assert doc.features[5].label() == "Pattern 4 around axis #4 of #3"
    doc.features[5].pattern.update(type="linear", dir="-ref", count=2, spacing=5)  # along it: down, off the part
    doc.rebuild(0)
    assert "lands off the part" in doc.errors[5]


def test_a_revolve_about_an_axis_step():
    doc = built(plate())
    add(doc, "axis", construction.new_axis("edge"), edge_at(doc, (40, 0, 5)))  # step 2: upright, at x=40 on XZ
    s = Sketch(standard_plane("XZ"))
    s.add_rect(42, 12, 44, 14)  # 2 x 2, 2 to 4 out from the axis, above the plate
    doc.features += [Feature("sketch", "P", sketch=s), Feature("revolve", sketch_ref=3, value=360, datum_ref=2)]
    doc.rebuild(0)
    assert doc.errors == {} and doc.part.volume == pytest.approx(PLATE + math.pi * (4 ** 2 - 2 ** 2) * 2, rel=1e-6)
    assert "axis #2" in doc.features[4].label()
    add(doc, "axis", construction.new_axis("edge"), edge_at(doc, (40, 15, 10)))  # step 5: along Y, across XZ
    doc.features[4].datum_ref = 5
    doc.move(5, 3)
    doc.rebuild(0)
    assert doc.errors == {5: "its axis must lie in the sketch's plane"}


# -- in the history

def test_a_sketch_stays_after_its_plane_and_keeps_its_place_if_the_plane_goes():
    doc = built(plate())
    add(doc, "plane", dict(construction.new_plane("offset", "XY"), dist=30))
    k = sketch_on(doc, 2, 0, 0, 5, 5)
    doc.rebuild(0)
    assert doc.uses(k) == [2] and "has to stay after" in doc.move_check(k, 1)
    doc.move(2, 0)  # the plane to the top: the sketch follows it
    assert doc.features[k].datum_ref == 0
    doc.delete(0)
    assert doc.features[k - 1].kind == "sketch" and doc.features[k - 1].datum_ref == -1
    assert doc.features[k - 1].sketch.plane.origin[2] == 30


def test_a_failed_plane_is_reported_on_what_uses_it():
    doc = built(plate())
    add(doc, "plane", construction.new_plane("offset", "face"), face(doc, (0, 0, 1)))
    k = sketch_on(doc, 2, 0, 0, 5, 5)
    doc.features.append(Feature("extrude", sketch_ref=k, value=2))
    doc.features[2].ref_sigs[0]["center"] = [500.0, 500.0, 500.0]  # its face can't be found
    doc.features[2].ref_sigs[0]["normal"] = [0.0, 1.0, 0.0]
    doc.rebuild(0)
    assert 2 in doc.errors and "the plane it is on (step 2) failed" in doc.errors[k]


def test_the_worker_builds_them_the_same_and_they_are_saved():
    doc = built(plate())
    add(doc, "plane", construction.new_plane("offset", "face"), face(doc, (0, 0, 1)))
    k = sketch_on(doc, 2, 0, 0, 5, 5)
    doc.features.append(Feature("extrude", sketch_ref=k, value=2))
    d = doc.to_dict()
    again = Document.from_dict(d, rebuild=False)
    again.features[1].value = 4
    apply_result(again, Builder().rebuild(again.to_dict()))
    assert again.errors == {} and again.features[k].sketch.plane.origin[2] == pytest.approx(14)
    loaded = Document.from_dict(again.to_dict())
    assert loaded.features[k].datum_ref == 2 and loaded.part.bounding_box().max.Z == pytest.approx(16)


# -- the tools

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch, holes=()):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = plate()
    for h in holes:
        drill(w.doc, at=h)
    w.rebuild()
    w.refresh()
    return w


def _mesh_face(w, normal):
    return next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is not None and np.allclose(f.normal, normal))


def test_plane_from_a_face_then_sketch_on_it(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.view.sel_faces = {_mesh_face(w, (0, 0, 1))}
    w._update_regions()
    assert "▱ Plane" in [a.text() for a in w.quick.more_menu.actions()]
    w.construct_plane()
    bar = w.tool_bar
    assert bar.active and w.doc.features[2].kind == "plane"
    bar.fields["dist"].setText("15")
    bar._changed()
    bar.finish()
    assert w.features.item(2).text() == "2: Plane 1 — Plane 15 mm from a face"
    assert w.view.construction_planes["#2"]["origin"][2] == pytest.approx(25)
    w.view.sel_plane = "#2"
    w._update_regions()
    assert w.quick.labels() == ["✏️ Sketch", "▱ Plane", "🗑", "⋯"] and w._selection_text() == "Plane 1"
    w.sketch_on_step()
    assert w.mode == "sketch" and w.doc.features[3].datum_ref == 2
    assert w.sketch.plane.origin[2] == pytest.approx(25)
    w.finish_sketch()
    w.features.setCurrentRow(2)
    w.edit_feature(w.features.item(2))
    w.tool_bar.fields["dist"].setText("5")
    w.tool_bar._changed()
    w.cancel()
    assert w.doc.features[2].datum["dist"] == 15


def test_an_axis_from_a_hole_wall_drives_a_pattern(qapp, monkeypatch):
    w = _window(monkeypatch, holes=[(20.0, 15.0, 10.0), (28.0, 15.0, 10.0)])
    wall = min((i for i, f in enumerate(w.doc.mesh.faces) if f.normal is None),
               key=lambda i: abs(w.doc.mesh.faces[i].center[0] - 20))
    w.view.sel_faces = {wall}
    w._update_regions()
    assert "⟋ Axis" in [a.text() for a in w.quick.more_menu.actions()]
    w.construct_axis()
    w.tool_bar.finish()
    assert w.doc.features[4].kind == "axis" and len(w.view.construction_axes) == 1
    w.pattern(3)
    bar = w.tool_bar
    assert ("ref:4", "Axis 1") in bar.choices["axis"][1].options
    bar._set_choice("type", "circular")
    bar._set_choice("axis", "ref:4")
    bar.fields["count_c"].setText("4")
    bar._changed()
    bar.finish()
    f = w.doc.features[5]
    assert f.datum_ref == 4 and f.pattern["axis"] == "ref" and w.doc.errors == {}
    assert (PLATE - w.doc.part.volume) / HOLE == pytest.approx(5)


def test_sketch_on_this_plane_is_offered_for_plane_steps_only(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.construct_plane()  # nothing selected: 10 above XY
    w.tool_bar.finish()
    assert w.doc.features[2].datum["at"]["origin"] == [0, 0, 10]
    action = next(a for a in w.step_actions if a.text() == "Sketch on this plane")
    w.features.setCurrentRow(2)
    action.trigger()
    assert w.mode == "sketch" and w.doc.features[3].datum_ref == 2
