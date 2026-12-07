"""Ribs (a sketched line fills the gap it closes off against the part) and lettering (text raised on or
cut into a flat face, or round the outside of a rod): as steps of the history, made, changed and saved."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Plane
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import icons, ribs
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane, standard_plane


def l_bracket():
    return Box(60, 30, 8, align=(Align.MIN,) * 3) + Box(8, 30, 50, align=(Align.MIN,) * 3)


def test_a_rib_fills_the_corner_its_line_closes_off():
    part = l_bracket()
    plane = Plane(origin=(0, 15, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0))
    rib = ribs.rib_solid(part, plane, [((8, 40), (50, 8))], 5.0)
    assert rib.volume == pytest.approx(0.5 * 32 * 42 * 5, rel=1e-3)  # the triangle, 5 thick
    bb = rib.bounding_box()
    assert (bb.min.Y, bb.max.Y) == pytest.approx((12.5, 17.5))  # half each side of the plane
    short = ribs.rib_solid(part, plane, [((20, 30), (40, 12))], 5.0)  # (carried on to the walls)
    assert short.volume > rib.volume * 0.8 and (part + short).is_valid
    with pytest.raises(ValueError, match="close off"):  # out in the open: nothing to fill against
        ribs.rib_solid(part, plane, [((30, 60), (70, 60))], 5.0)
    with pytest.raises(ValueError, match="thickness"):
        ribs.rib_solid(part, plane, [((8, 40), (50, 8))], 0)


def test_lettering_flat_and_round():
    box = Box(60, 30, 10)
    top = max(box.faces(), key=lambda f: f.center().Z)
    t = ribs.new_lettering("AB")
    raised = ribs.lettering_solid(top, t)
    bb = raised.bounding_box()
    assert bb.max.Z == pytest.approx(6.0) and bb.min.Z < 5.0 + 1e-6  # 1 mm up from the face (and into it a hair)
    assert abs((bb.min.X + bb.max.X) / 2) < 0.5  # its middle on the face's middle
    moved = ribs.lettering_solid(top, {**t, "dx": 10, "dy": -5}).bounding_box()
    assert (moved.min.X + moved.max.X) / 2 == pytest.approx((bb.min.X + bb.max.X) / 2 + 10, abs=1e-6)
    front = min(box.faces(), key=lambda f: f.center().Y)
    cut = ribs.lettering_solid(front, {**t, "cut": True})
    assert cut.bounding_box().max.Y == pytest.approx(-14.0, abs=0.02)  # into the front face (y = -15)
    letters = sorted(cut.solids(), key=lambda s: s.center().X)
    assert letters[0].bounding_box().max.Z > 0 and letters[0].center().X < letters[1].center().X  # A then B
    rod = Cylinder(15, 40)
    side = next(f for f in rod.faces() if f.geom_type.name == "CYLINDER")
    wrapped = ribs.lettering_solid(side, t)
    a, b = sorted(wrapped.solids(), key=lambda s: s.center().X)
    assert a.center().Y < -14 and b.center().Y < -14  # on the front of the rod, reading left to right
    assert (rod + wrapped).is_valid
    from build123d import Rot
    over = Rot(180, 0, 0) * Cylinder(15, 40)  # (its axis the other way: the letters still upright)
    face = next(f for f in over.faces() if f.geom_type.name == "CYLINDER")
    left = []
    for shape in (side, face):
        got = ribs.lettering_solid(shape, {**t, "text": "AT", "dy": 5})
        a2, t2 = sorted(got.solids(), key=lambda s: s.center().X)
        left.append(a2.volume)
        assert a2.center().Y < -14 and t2.center().Y < -14
        top_a = a2.bounding_box()
        assert (top_a.min.Z + top_a.max.Z) / 2 == pytest.approx(5, abs=1.0)  # Up moves it up
    assert left[0] == pytest.approx(left[1], rel=1e-3)  # the A on the left both ways round
    turned = ribs.lettering_solid(side, {**t, "turn": 90})
    assert all(s.center().X > 14 for s in turned.solids())  # a quarter turn round: on the right side
    hole = Box(40, 40, 10) - Cylinder(8, 20)
    wall = next(f for f in hole.faces() if f.geom_type.name == "CYLINDER")
    with pytest.raises(ValueError, match="outside"):
        ribs.lettering_solid(wall, t)
    with pytest.raises(ValueError, match="text"):
        ribs.lettering_solid(top, {**t, "text": "  "})


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    return win


def test_rib_and_lettering_steps_in_the_window(w, tmp_path):
    side = Sketch(standard_plane("XZ"))  # (an L in the front plane, extruded back 30)
    pts = [side.add_point(u, v) for u, v in [(0, 0), (60, 0), (60, 8), (8, 8), (8, 50), (0, 50)]]
    for p, q in zip(pts, pts[1:] + pts[:1]):
        side.add_line(p, q)
    side.solve()
    w.doc = Document([Feature("sketch", "L", sketch=side), Feature("extrude", "Bracket", sketch_ref=0, value=-30)])
    w.rebuild()
    assert not w.doc.errors
    before = w.doc.part.volume
    mid = Sketch(SketchPlane(origin=(0.0, 15.0, 0.0), xdir=(1.0, 0.0, 0.0), normal=(0.0, -1.0, 0.0)))
    mid.add_line(mid.add_point(8, 40), mid.add_point(50, 8))
    w.doc.add(Feature("sketch", "Rib line", sketch=mid))
    w.rebuild()
    w.features.setCurrentRow(2)
    w.rib()
    assert w.tool_bar.active
    w.tool_bar.fields["value"].setText("5")
    w.tool_bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "rib" and not w.doc.errors and f.label() == "Rib 5 mm thick of #2"
    assert w.doc.part.volume - before == pytest.approx(0.5 * 32 * 42 * 5, rel=1e-3)
    assert len(w.doc.part.solids()) == 1
    w.edit_feature(w.features.item(3))  # thicker
    w.tool_bar.fields["value"].setText("8")
    w.tool_bar.finish()
    assert w.doc.part.volume - before == pytest.approx(0.5 * 32 * 42 * 8, rel=1e-3)
    # lettering on the base's top
    top = next(i for i, fc in enumerate(w.doc.mesh.faces) if fc.normal is not None and fc.normal[2] > 0.9
               and abs(fc.center[2] - 8) < 1e-6 and fc.center[0] > 30)
    w.view.sel_faces = {top}
    w.lettering()
    w.tool_bar.set_values({"text": "OK", "size": 6.0, "way": "cut"})
    w.tool_bar.finish()
    g = w.doc.features[-1]
    assert g.kind == "lettering" and not w.doc.errors and g.lettering["text"] == "OK" and g.lettering["cut"]
    assert g.label() == 'Lettering "OK" 6 mm, cut 1 mm'
    with_rib = before + 0.5 * 32 * 42 * 8
    assert w.doc.part.volume < with_rib - 1
    assert w._last_lettering["text"] == "OK"  # (the next starts as this one)
    # saved and read back
    path = str(tmp_path / "bracket.rcad")
    w.doc.save(path)
    again = Document.load(path)
    assert [x.kind for x in again.features][-2:] == ["rib", "lettering"]
    assert again.features[-1].lettering == g.lettering and not again.errors
    assert again.part.volume == pytest.approx(w.doc.part.volume, rel=1e-6)
    # a rod's outside takes it too; a picked edge doesn't
    w.view.sel_faces = set()
    w.lettering()
    assert not w.tool_bar.active
    assert icons.for_action("⟋ Rib") == "rib" and icons.for_action("𝐀 Lettering") == "lettering"
    assert icons.BY_KIND["rib"] in icons.ICONS and icons.BY_KIND["lettering"] in icons.ICONS


def test_a_rods_seam_is_no_edge_to_pick(w):
    """A round face's seam (where it closes on itself) is in the mesh but can't be picked: a click on
    the middle of a thin rod is on the rod."""
    from rcad import imports
    rod = Cylinder(3, 40)
    w.doc = Document([Feature("import", "Rod", imported={"name": "rod", "format": "step", "bodies": 1,
                                                          "brep": imports.pack(rod)})])
    w.rebuild()
    m = w.doc.mesh
    assert len(m.edge_seam) == len(m.edges) and sum(m.edge_seam) == 1
    seam = m.edge_seam.index(True)
    assert m._edge_shapes[seam].geom_type.name == "LINE"
    v = w.view
    picked = set(v._seg_edge[v._pick_segs]) if v._pick_segs is not None else set(range(len(m.edges)))
    assert seam not in picked and len(picked) == len(m.edges) - 1
