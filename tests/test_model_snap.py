"""Drawing in a sketch snaps to the model, brings the edge in, and is held to it."""
import time

import numpy as np
import pytest
from build123d import Box, Cylinder, Pos, export_stl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import imports, model_snap
from rcad.kernel import Feature
from rcad.sketch import Sketch, SketchPlane

from test_holes import drill, plate

TOP = SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1))


def model(part, plane=TOP):
    return model_snap.ModelEdges(part, plane)


def at(m, uv, sk=None, tol=1.0, **kw):
    return model_snap.snap(sk or Sketch(m.plane), m, uv, tol, **kw)


@pytest.fixture
def part():
    doc = plate()  # 40 x 30 x 10, a corner at the origin
    drill(doc, at=(10.0, 8.0, 10.0))  # M3, right through
    return doc.part


def test_corners_middles_centres_and_edges(part):
    m = model(part)
    for uv, where, kind, what in [((39.6, 29.7), (40, 30), "point", "point"), ((20.3, 0.4), (20, 0), "midpoint", "midpoint"),
                                  ((10.2, 8.3), (10, 8), "point", "centre"), ((39.5, 5), (40, 5), "on_line", "on"),
                                  ((10, 9.9), (10, 9.7), "on_circle", "on")]:
        s = at(m, uv, tol=0.8)
        assert (s.kind, s.model[1]) == (kind, what) and s.uv == pytest.approx(where, abs=1e-6)
    assert at(m, (25, 15)).model is None and at(m, (39.6, 29.7), smart=False).model is None
    assert at(m, (39.5, 5), curves=False).model is None


def test_the_sketchs_own_points_come_first(part):
    sk = Sketch(TOP)
    sk.add_point(39.5, 29.5)
    s = at(model(part), (39.7, 29.8), sk)
    assert s.point == 0 and s.model is None


def test_level_with_a_point_where_it_crosses_an_edge(part):
    sk = Sketch(TOP)
    sk.add_point(25, 12)
    s = at(model(part), (39.6, 12.3), sk)
    assert s.kind == "on_line" and s.align == [("h", 0)] and s.uv == pytest.approx((40, 12))


def test_bringing_in_and_taking_out(part):
    m, sk = model(part), Sketch(TOP)
    s, new = model_snap.bring_in(sk, m, at(m, (39.6, 29.7)))
    assert new and s.model is None and tuple(sk.points[s.point]) == pytest.approx((40, 30))
    again, none = model_snap.bring_in(sk, m, at(m, (39.6, 29.7)))
    assert none is None and again.point == s.point and len(sk.projected) == 1
    sig = sk.projected[0]["sig"]
    sk.add_circle(s.point, 2)
    assert not model_snap.drop_unused(sk, [sig])  # a circle is on its end
    sk.delete("c", 0)
    assert model_snap.drop_unused(sk, [sig]) and not (sk.points or sk.lines or sk.projected or sk.constraints)


def test_off_the_plane_and_a_meshs_walls(tmp_path):
    part = Box(40, 30, 10) + Pos(0, 0, 10) * Cylinder(8, 10)
    base = SketchPlane((0, 0, -20), (1, 0, 0), (0, 0, 1))  # below it all
    assert at(model(part, base), (19.6, 14.7)).uv == pytest.approx((20, 15))
    assert at(model(part, base), (0.2, 0.2)).model[1] == "centre"
    export_stl(part, str(tmp_path / "p.stl"), tolerance=0.01, angular_tolerance=0.2)
    mesh = imports.unpack(imports.read(str(tmp_path / "p.stl"))["brep"])
    across = SketchPlane((0, -40, 0), (1, 0, 0), (0, -1, 0))  # from the front the pin's walls are upright lines
    s = at(model(mesh, across), (3, 11))
    assert s.model is None
    assert at(model(mesh, across), (19.6, 0.5)).uv[0] == pytest.approx(20)  # the box's own edge still counts


def test_many_edges_are_quick_and_only_those_on_the_plane(monkeypatch, part):
    monkeypatch.setattr(model_snap, "MANY_EDGES", 3)
    m = model(part, SketchPlane((0, 0, -5), (1, 0, 0), (0, 0, 1)))
    assert not m.edges and at(m, (39.6, 29.7)).model is None
    assert len(model(part).edges) == 5


# -- in the app
@pytest.fixture
def win(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.view.resize(1000, 700)
    export_stl(Pos(20, 15, 5) * Box(40, 30, 10), str(tmp_path / "part.stl"))
    assert w.import_file(str(tmp_path / "part.stl"))
    w.doc.add(Feature("sketch", "S", sketch=Sketch(TOP)))
    w.rebuild()
    w.enter_sketch(1)
    w.view.camera.dist = 120
    yield w
    assert app is not None


def xy(w, uv):
    return w.view.camera.project(np.array([w.sketch.plane.to3d(*uv)], float), 1000, 700)[0][:2]


def click(w, uv, mods=Qt.NoModifier):
    w.on_click(*xy(w, uv), Qt.LeftButton, mods)


def test_a_line_drawn_on_an_imported_part_follows_it(win):
    w = win
    w.set_tool("line")
    w.sketcher.update_preview(*xy(w, (0.3, 0.3)))
    assert "the model's corner" in w.statusBar().currentMessage() and w.view.snap_mark["kind"] == "point"
    click(w, (0.3, 0.3))
    click(w, (39.7, 11))
    w.cancel()
    sk = w.sketch
    drawn = [i for i in range(len(sk.lines)) if ("l", i) not in sk.projected_items()]
    assert len(drawn) == 1 and len(sk.projected) == 2 and sk.construction == sk.projected_items()
    a, b = sk.lines[drawn[0]]
    assert sk.points[a] == pytest.approx([0, 0]) and sk.points[b][0] == pytest.approx(40)
    w.finish_sketch()
    f = w.doc.features[0]
    f.imported["edit"] = {"scale": 1.5}
    f.version += 1
    w.rebuild()
    assert not w.doc.errors and w.doc.features[1].sketch.points[b][0] == pytest.approx(60)


def test_what_isnt_used_doesnt_stay(win):
    w = win
    w.set_tool("circle")
    click(w, (0.3, 0.3))
    assert len(w.sketch.projected) == 1
    w.cancel()  # Esc
    assert not w.sketch.projected and not w.sketch.points
    w.set_tool("polygon")
    click(w, (20, 11))
    click(w, (39.7, 11))  # only how big it is
    assert not w.sketch.projected
    w.set_tool("circle")
    click(w, (0.3, 0.3))
    click(w, (5, 4))
    assert len(w.sketch.projected) == 1
    w.undo()
    w.undo()
    assert not w.sketch.projected


def test_turned_off_or_with_ctrl(win):
    w = win
    w.set_tool("line")
    click(w, (0.3, 0.3), Qt.ControlModifier)
    assert not w.sketch.projected
    w.cancel()
    w.model_snap_action.trigger()
    assert w.sketcher.snap_at(*xy(w, (0.3, 0.3)), Qt.NoModifier).model is None
    w.model_snap_action.trigger()
    assert w.sketcher.snap_at(*xy(w, (0.3, 0.3)), Qt.NoModifier).model is not None


def test_what_comes_after_the_sketch_isnt_snapped_to(win):
    w = win
    sk = w.sketch
    sk.add_rect(5, 5, 15, 15)
    w.finish_sketch()
    w.doc.add(Feature("extrude", sketch_ref=1, value=8))
    w.rebuild()
    assert not w.doc.errors
    other = Sketch(SketchPlane((0, 0, 18), (1, 0, 0), (0, 0, 1)))
    w.doc.add(Feature("sketch", "T", sketch=other))
    w.rebuild()
    w.enter_sketch(3)
    assert len([o for o in w.sketcher.model_edges().off if not o]) == 4  # the new block's top
    w.finish_sketch()
    w.enter_sketch(1)
    m = w.sketcher.model_edges()
    assert not any(abs(s[0] - 15) < 1e-6 for spot in m.spots for s in [spot[0]])
    assert w.sketcher.snap_at(*xy(w, (0.3, 0.3)), Qt.NoModifier).model is not None


def test_a_sketch_made_before_the_import_moves_after_it(win):
    w = win
    w.finish_sketch()
    assert w.move_feature(1, 0)
    assert [f.kind for f in w.doc.features] == ["sketch", "import"]
    w.enter_sketch(0)
    w.view.camera.dist = 120
    w.set_tool("line")
    w.sketcher.update_preview(*xy(w, (0.3, 0.3)))
    assert "the model's corner" in w.statusBar().currentMessage() and w.sketch_index == 0  # (not by looking)
    click(w, (0.3, 0.3))
    assert [f.kind for f in w.doc.features] == ["import", "sketch"] and w.sketch_index == 1
    assert "now comes after part" in w.statusBar().currentMessage()
    click(w, (39.7, 11))
    w.cancel()
    assert len(w.sketch.projected) == 2 and w.view.sketch is w.sketch
    w.undo()
    assert len(w.sketch.projected) == 1  # its own undo steps came along
    w.redo()
    w.finish_sketch()
    assert not w.doc.errors
    w.undo()  # the sketch as it was, where it was
    assert [f.kind for f in w.doc.features] == ["sketch", "import"] and not w.doc.features[0].sketch.projected


def test_projecting_by_hand_moves_it_too_but_not_onto_its_own_work(win, monkeypatch):
    w = win
    w.sketch.add_rect(5, 5, 15, 15)
    w.finish_sketch()
    w.doc.add(Feature("extrude", sketch_ref=1, value=8))
    w.rebuild()
    w.enter_sketch(1)
    m = w.doc.mesh

    def edge(x, z):
        return next(i for i, e in enumerate(m._edge_shapes) if abs((e @ 0.5).X - x) < 1e-4 and abs((e @ 0.5).Z - z) < 1e-4)
    w.set_tool("project")
    monkeypatch.setattr(w.view, "pick_edge", lambda x, y, px=7.0: edge(15, 18))  # the extrusion's own top
    w.sketcher.click(0, 0, None)
    assert not w.sketch.projected and "built from this sketch" in w.statusBar().currentMessage()
    monkeypatch.setattr(w.view, "pick_edge", lambda x, y, px=7.0: edge(40, 10))
    w.sketcher.click(0, 0, None)
    assert len(w.sketch.projected) == 1 and w.sketch_index == 1
    w.finish_sketch()
    assert not w.doc.errors


def test_hovering_a_big_mesh_keeps_up():
    from build123d import Sphere
    part = Sphere(10)
    v, t = part.tessellate(0.02, 0.15)
    from rcad import mesh
    solid = mesh.solids(*mesh.weld([tuple(p) for p in v], t))[0]
    start = time.perf_counter()
    m = model(solid, SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)))
    built = time.perf_counter() - start
    start = time.perf_counter()
    for k in range(50):
        at(m, (k / 5, 3))
    assert built < 10 and (time.perf_counter() - start) / 50 < 0.02
    print(len(solid.edges()), built)
