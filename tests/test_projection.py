"""Model edges projected into a sketch: held where the edge falls, and following the part."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import holes, projection
from rcad.kernel import Feature
from rcad.sketch import Constraint, Sketch, SketchPlane

from test_holes import drill, plate

TOP = SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1))


def edge(part, kind, x=None, z=10.0):
    """The edge at height z of a kind ("LINE" or "CIRCLE"), the line one with its middle at x."""
    return next(e for e in part.edges() if e.geom_type.name == kind and abs((e @ 0.5).Z - z) < 1e-6
                and (x is None or abs((e @ 0.5).X - x) < 1e-6))


def projected_doc():
    """A 40 x 30 x 10 plate with an M3 hole at (10, 8); a sketch on top with the plate's right edge
    and the hole projected, and a circle kept 5 from that edge."""
    doc = plate()
    drill(doc, at=(10.0, 8.0, 10.0))
    sk = Sketch(TOP)
    assert projection.project(sk, doc.part, edge(doc.part, "LINE", x=40)) == ("l", 0)
    assert projection.project(sk, doc.part, edge(doc.part, "CIRCLE")) == ("c", 0)
    c = sk.add_point(30, 15)
    sk.add_circle(c, 2)
    sk.constraints += [Constraint("spacing", [c, 0], 5.0), Constraint("diameter", [1], 4.0),
                       Constraint("phorizontal", [sk.circles[0][0], c])]
    assert sk.solve() and sk.status == "fully constrained"
    doc.features += [Feature("sketch", "P", sketch=sk), Feature("extrude", sketch_ref=3, value=3)]
    doc.rebuild(0)
    assert not doc.errors
    return doc, sk


def test_projected_edges_are_held_reference_geometry():
    doc, sk = projected_doc()
    assert sk.projected_items() == {("l", 0), ("c", 0)} and sk.construction == {("l", 0), ("c", 0)}
    assert sorted(map(tuple, (sk.points[p] for p in sk.projected_points()))) == [(10, 8), (40, 0), (40, 30)]
    assert sk.circles[0][1] == pytest.approx(1.7)
    assert sk.points[3] == pytest.approx([35, 8])
    assert Sketch.from_dict(sk.to_dict()).projected == sk.projected  # saved with the sketch


def test_they_follow_the_part_when_earlier_steps_change():
    doc, sk = projected_doc()
    base = doc.features[0].sketch
    base.points[1][0] = base.points[2][0] = 50.0  # the plate grows to 50 wide
    base.version += 1
    doc.features[2].hole.update(holes.preset("M5"), size="M5")
    doc.features[2].version += 1
    doc.rebuild(0)
    assert not doc.errors, doc.errors
    assert sk.points[3] == pytest.approx([45, 8])  # still 5 from the edge, level with the hole
    assert sk.circles[0][1] == pytest.approx(holes.preset("M5")["d"] / 2)


def test_an_edge_that_is_gone_fails_the_sketch():
    doc, sk = projected_doc()
    doc.features[2].visible = False  # no hole any more
    doc.rebuild(0)
    assert "projected edge 2" in doc.errors[3] and 4 in doc.errors


def test_what_cannot_be_projected():
    doc = plate()
    doc.rebuild(0)
    sk = Sketch(TOP)
    up = next(e for e in doc.part.edges() if abs(abs((e @ 1).Z - (e @ 0).Z) - 10) < 1e-6)
    with pytest.raises(projection.ProjectError, match="point"):
        projection.project(sk, doc.part, up)
    side = Sketch(SketchPlane((0, 0, 0), (1, 0, 0), (0, -1, 0)))  # the front: the top edges project
    projection.project(side, doc.part, edge(doc.part, "LINE", x=20))
    with pytest.raises(projection.ProjectError, match="already"):
        projection.project(side, doc.part, edge(doc.part, "LINE", x=20))
    drill(doc, at=(10.0, 8.0, 10.0))
    with pytest.raises(projection.ProjectError, match="ellipse"):
        projection.project(side, doc.part, edge(doc.part, "CIRCLE"))


def test_deleting_projected_geometry_forgets_its_edge():
    doc, sk = projected_doc()
    sk.delete("l", 0)
    assert sk.projected == [{"sig": sk.projected[0]["sig"], "item": ["c", 0]}]
    sk.delete("c", 0)
    assert sk.projected == []


def test_the_rebuild_worker_sends_the_new_places_back():
    from rcad.worker import Builder, apply_result
    doc, sk = projected_doc()
    base = doc.features[0].sketch
    base.points[1][0] = base.points[2][0] = 50.0
    base.version += 1
    r = Builder().rebuild(doc.to_dict())
    assert not r["errors"]
    assert sk.points[3] == pytest.approx([35, 8])  # (the worker's copy moved, not this one)
    apply_result(doc, r)
    assert sk.points[3] == pytest.approx([45, 8]) and sk.points[0] == pytest.approx([50, 30])


# -- the tool

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_project_tool(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = plate()
    drill(w.doc, at=(10.0, 8.0, 10.0))
    w.rebuild()
    w.refresh()
    m = w.doc.mesh
    top = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[2] > 0.9
               and abs(m.face_point(i)[2] - 10) < 1e-6)
    w.view.sel_faces = {top}
    w.shortcut_sketch()
    assert w.mode == "sketch"
    w.set_tool("project")
    right = next(i for i, e in enumerate(m._edge_shapes)
                 if e.geom_type.name == "LINE" and abs((e @ 0.5).X - 40) < 1e-6 and abs((e @ 0.5).Z - 10) < 1e-6)
    monkeypatch.setattr(w.view, "pick_edge", lambda x, y, px=7.0: right)
    w.sketcher.click(0, 0, None)
    sk = w.sketch
    assert len(sk.projected) == 1 and len(sk.lines) == 1
    w.sketcher.click(0, 0, None)  # again: already there, nothing added and no undo step
    assert len(sk.projected) == 1 and "already" in w.statusBar().currentMessage()
    monkeypatch.setattr(w.view, "pick_edge", lambda x, y, px=7.0: None)
    monkeypatch.setattr(w.view, "pick_face", lambda x, y: top)
    w.sketcher.click(0, 0, None)  # the face: the rest of its outline and the hole
    assert len(sk.lines) == 4 and len(sk.circles) == 1 and len(sk.projected) == 5
    assert len(sk.projected_points()) == 5  # the corners are shared
    assert w.statusBar().currentMessage().startswith("Projected 4 edge(s).")
    w.undo()
    assert len(w.sketch.projected) == 1
