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


def holes_in(doc):
    return round((PLATE - doc.part.volume) / HOLE, 6)


def mirror(doc, step, **kw):
    p = patterns.new_pattern("mirror")
    ref = kw.pop("datum_ref", -1)
    p.update(kw)
    doc.features.append(Feature("pattern", section_refs=[step], pattern=p, datum_ref=ref))
    doc.rebuild(0)
    return doc.features[-1]


def hole_centres(doc):
    return sorted((round(e.arc_center.X, 6), round(e.arc_center.Y, 6)) for e in doc.part.edges()
                  if e.geom_type.name == "CIRCLE" and e.arc_center.Z > 9)


def add_plane(doc, d, *shapes):
    topo = refs.Topology(doc.part)
    doc.features.append(Feature("plane", "Plane", datum=d, ref_sigs=[refs.face_signature(topo, s) for s in shapes]))
    doc.rebuild(0)
    return len(doc.features) - 1


# -- a step, mirrored

def test_a_hole_mirrored_across_a_world_plane_follows_the_original():
    doc = plate()
    hole = drill(doc, at=(5.0, 5.0, 10.0))
    f = mirror(doc, 2, plane="YZ", offset=20)
    assert doc.errors == {} and holes_in(doc) == 2 and hole_centres(doc) == [(5, 5), (35, 5)]
    assert f.label() == "Mirror #2 across YZ at 20 mm"
    hole.hole["from"][0]["dist"] += 3  # the original moves: so does its mirror image
    hole.version += 1
    doc.rebuild(0)
    xs = [c[0] for c in hole_centres(doc)]
    assert xs[0] + xs[1] == pytest.approx(40) and xs[0] != 5


def test_a_boss_mirrored_across_a_construction_plane():
    doc = plate()
    doc.rebuild(0)
    sides = [f for f in doc.part.faces() if f.geom_type.name == "PLANE" and abs(f.normal_at().X) > 0.9]
    plane = add_plane(doc, construction.new_plane("mid"), *sides)  # step 2: x = 20
    s = Sketch(standard_plane("XY"))
    s.add_rect(2, 2, 6, 6)
    doc.features += [Feature("sketch", "B", sketch=s), Feature("extrude", sketch_ref=3, value=-3)]
    f = mirror(doc, 4, plane="ref", datum_ref=plane)
    assert doc.errors == {} and doc.part.volume == pytest.approx(PLATE + 2 * 16 * 3)
    assert doc.part.bounding_box().min.Z == pytest.approx(-3) and f.label() == "Mirror #4 across plane #2"
    xs = sorted(round(e.center().X, 6) for e in doc.part.faces()
                if e.geom_type.name == "PLANE" and e.normal_at().Z < -0.9 and e.center().Z < -1)
    assert xs == [4, 36]  # the boss and its mirror image


def test_a_mirror_off_the_part_is_reported():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    mirror(doc, 2, plane="YZ", offset=60)
    assert doc.errors == {3: "the mirrored copy lands off the part"}


# -- bodies, across a plane step and turned about an axis step

def test_a_body_mirrored_across_a_plane_step_and_turned_about_an_axis_step():
    doc = plate()
    doc.rebuild(0)
    right = next(f for f in doc.part.faces() if f.geom_type.name == "PLANE" and f.normal_at().X > 0.9)
    plane = add_plane(doc, dict(construction.new_plane("offset", "face"), dist=5), right)  # x = 45
    body = refs.body_signature(doc.part.solids()[0])
    doc.features.append(Feature("mirror", ref_sigs=[body], plane="ref", datum_ref=plane, copy=True))
    doc.rebuild(0)
    assert doc.errors == {} and doc.part.volume == pytest.approx(2 * PLATE)
    assert doc.part.bounding_box().max.X == pytest.approx(90) and "plane #2" in doc.features[3].label()

    doc = plate()
    doc.rebuild(0)
    edge = min(doc.part.edges(), key=lambda e: np.linalg.norm(refs._vec(e @ 0.5) - (40, 15, 10)))
    doc.features.append(Feature("axis", "A", datum=construction.new_axis("edge"),
                                ref_sigs=[refs.edge_signature(refs.Topology(doc.part), edge)]))
    doc.features.append(Feature("move", ref_sigs=[refs.body_signature(doc.part.solids()[0])], angle=180,
                                rot_axis="ref", datum_ref=2))
    doc.rebuild(0)
    bb = doc.part.bounding_box()
    assert doc.errors == {} and (bb.min.X, bb.max.X, bb.min.Z, bb.max.Z) == pytest.approx((40, 80, 10, 20))
    assert "about axis #2" in doc.features[3].label()


def test_the_worker_mirrors_the_same_and_it_is_saved():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    p = patterns.new_pattern("mirror")
    p.update(plane="XZ", offset=15)
    doc.features.append(Feature("pattern", section_refs=[2], pattern=p))
    apply_result(doc, Builder().rebuild(doc.to_dict()))
    assert doc.errors == {} and hole_centres(doc) == [(5, 5), (5, 25)]
    assert hole_centres(Document.from_dict(doc.to_dict())) == [(5, 5), (5, 25)]


# -- the tools

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = plate()
    drill(w.doc, at=(5.0, 5.0, 10.0))
    w.rebuild()
    w.refresh()
    return w


def _hole_wall(w):
    return next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is None)


def test_mirror_a_hole_from_its_wall(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.view.sel_faces = {_hole_wall(w)}
    w._update_regions()
    assert "⇋ Mirror" in [a.text() for a in w.quick.more_menu.actions()]
    w.mirror_step()
    bar = w.tool_bar
    assert bar.active and bar.fields["offset"].value() == pytest.approx(20)  # through the part's middle
    assert hole_centres(w.doc) == [(5, 5), (35, 5)]
    bar._set_choice("plane", "XZ")
    bar._changed()
    assert bar.fields["offset"].value() == pytest.approx(15) and hole_centres(w.doc) == [(5, 5), (5, 25)]
    bar.finish()
    assert w.features.item(3).text() == "3: Mirror #2 across XZ at 15 mm"
    w.edit_feature(w.features.item(3))
    assert "plane" in w.tool_bar.choices and "count" not in w.tool_bar.fields  # the mirror's own settings
    w.tool_bar.fields["offset"].setText("10")
    w.cancel()
    assert w.doc.features[3].pattern["offset"] == pytest.approx(15) and holes_in(w.doc) == 2


def test_mirror_a_step_across_the_selected_construction_plane(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.construct_plane()  # nothing selected: 10 above XY
    w.tool_bar._set_choice("base", "YZ")
    w.tool_bar.fields["dist"].setText("20")
    w.tool_bar._changed()
    w.tool_bar.finish()
    w.view.sel_plane = "#3"
    w.features.setCurrentRow(2)
    next(a for a in w.step_actions if a.text() == "Mirror this step…").trigger()
    f = w.doc.features[4]
    assert f.pattern["plane"] == "ref" and f.datum_ref == 3 and not w.tool_bar.fields["offset"].isVisibleTo(w.tool_bar)
    w.tool_bar.finish()
    assert w.doc.errors == {} and hole_centres(w.doc) == [(5, 5), (35, 5)]
    assert w.features.item(4).text() == "4: Mirror #2 across plane #3"


def test_body_mirror_and_move_offer_construction_steps(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.construct_plane()
    w.tool_bar.finish()
    w.view.sel_faces = set(range(len(w.doc.mesh.faces)))  # the whole body
    w.mirror_bodies()
    bar = w.tool_bar
    assert ("ref:3", "Plane 1") in bar.choices["plane"][1].options
    bar._set_choice("plane", "ref:3")
    bar._changed()
    assert not bar.fields["offset"].isVisibleTo(bar)
    bar.finish()
    f = w.doc.features[4]
    assert f.plane == "ref" and f.datum_ref == 3 and w.doc.errors == {}
    assert w.doc.part.bounding_box().max.Z == pytest.approx(20)  # mirrored up across z = 10
