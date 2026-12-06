"""Draft and overhang analysis: faces coloured by their angle to a direction, counted, and the tool
that shows them (nothing in the project changes); wall thickness and clearance: faces coloured by how
thin their wall is, or how narrow the gap they face."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Box, Compound, Cone, Cylinder, Pos
from PySide6.QtWidgets import QApplication

from rcad import analysis, imports
from rcad.kernel import Document, Feature, build_mesh


def classes_by_face(shape, kind, way, angle):
    m = build_mesh(shape)
    c = analysis.classify(kind, m.verts, m.tris, analysis.direction(way), angle)
    rep = analysis.face_report(c, m.tri_face, analysis.tri_areas(m.verts, m.tris), kind)
    return m, c, rep


def test_a_box_has_walls_without_draft_and_a_top_and_bottom():
    m, c, rep = classes_by_face(Box(10, 10, 10), "draft", "+z", 1.0)
    # the top faces the pull; the four walls are straight (need draft); the bottom is an undercut
    assert rep["faces"] == {"good": 1, "needs": 4, "bad": 1}
    assert analysis.summary("draft", rep).startswith("⚠")
    assert rep["area"]["needs"] == pytest.approx(400, rel=1e-3)


def test_a_cone_has_draft_on_its_side():
    # the side leans out 45° (radius 5 over a height 5): enough for 1°, not for 50°
    _m, _c, rep = classes_by_face(Cone(5, 0, 5), "draft", "+z", 1.0)
    assert rep["faces"] == {"good": 1, "bad": 1}  # (its bottom is the other half's)
    _m, _c, rep = classes_by_face(Cone(5, 0, 5), "draft", "+z", 50.0)
    assert rep["faces"].get("needs") == 1
    # pulled the other way round, the side is an undercut
    _m, _c, rep = classes_by_face(Cone(5, 0, 5), "draft", "-z", 1.0)
    assert rep["faces"] == {"bad": 1, "good": 1}


def test_overhangs_and_the_build_plate():
    # a T: a 30 × 10 bar on a 10 × 10 post; the bar's undersides overhang, the post's foot is on the plate
    t = Pos(0, 0, 5) * Box(10, 10, 10) + Pos(0, 0, 12) * Box(30, 10, 4)
    m, c, rep = classes_by_face(t, "overhang", "+z", 45.0)
    assert rep["faces"]["bed"] == 1 and rep["faces"]["bad"] == 2
    under = c == "bad"
    assert np.allclose(m.verts[m.tris[under]][..., 2], 10.0)  # (the bar's undersides, 10 up)
    # printed on its side nothing hangs out so far
    _m, _c, rep = classes_by_face(t, "overhang", "+y", 45.0)
    assert rep["faces"].get("bad", 0) == 0 and analysis.summary("overhang", rep).startswith("✓")


def test_colours_follow_the_classes():
    rgb = analysis.colours(np.array(["good", "bad", "bed"], object))
    assert np.allclose(rgb[1], analysis.COLOURS["bad"]) and rgb.dtype == np.float32


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = Document([Feature("component", "block", imported={"name": "block", "format": "step", "bodies": 1,
                                                                "brep": imports.pack(Box(10, 10, 10))})])
    win.rebuild()
    win.dirty = False
    return win


def test_the_tool_colours_the_view_and_puts_it_back(w):
    w.set_display("wireframe", save=False)
    assert w.analyse("draft")
    assert w.view.analysis is not None and len(w.view.analysis) == len(w.view.mesh.tris)
    assert w.view.style == "shaded_edges"  # (to see the colours)
    tool = w.analysis_tool
    assert "Undercut: 1" in tool.key.text() and "Needs draft: 4" in w.statusBar().currentMessage()
    colours, _o, _s = w.view._look_arrays()
    assert np.allclose(colours[0, :3], w.view.analysis[0])
    w.tool_bar.set_values({"dir": "-z"})  # pulled down: now the bottom is good and the top undercut
    assert tool.settings["draft"][0] == "-z" and tool.report["faces"] == {"good": 1, "needs": 4, "bad": 1}
    before = w.doc.to_dict()
    w._settle_session()  # (✓)
    assert w.view.analysis is None and not tool.key.isVisible() and w.view.style == "wireframe"
    assert w.doc.to_dict() == before and not w.dirty
    assert w.analyse("overhang") and tool.report["faces"]["bed"] == 1
    w._cancel_session()
    assert w.view.analysis is None
    assert w.analysis_tool.settings["draft"][0] == "-z"  # (remembered)


def test_wall_thickness_finds_the_thin_walls():
    # a 40 × 40 × 10 tray: a 1 mm floor and 1.5 mm walls
    tray = Box(40, 40, 10) - Pos(0, 0, 1) * Box(37, 37, 10)
    m = build_mesh(tray)
    c, d = analysis.measure("thickness", m.verts, m.tris, 2.0)
    assert sorted(set(np.round(d[np.isfinite(d)], 6))) == [1.0, 1.5]
    assert (c == "bad").any() and (c == "good").any()  # (the rims are 10 deep: thick enough)
    c, _d = analysis.measure("thickness", m.verts, m.tris, 1.2)
    rep = analysis.face_report(c, m.tri_face, analysis.tri_areas(m.verts, m.tris), "thickness")
    assert rep["faces"]["bad"] == 2  # only the floor's two sides
    # a tube's round wall, 1 mm thick, by its many triangles
    tube = build_mesh(Cylinder(20, 30) - Cylinder(19, 30))
    _c, d = analysis.measure("thickness", tube.verts, tube.tris, 1.5)
    assert np.nanmin(d) == pytest.approx(1.0, abs=0.01)


def test_clearance_finds_the_tight_gaps():
    two = build_mesh(Compound([Box(10, 10, 10), Pos(10.3, 0, 0) * Box(10, 10, 10)]))
    c, d = analysis.measure("clearance", two.verts, two.tris, 0.5)
    assert sorted(set(np.round(d[np.isfinite(d)], 6))) == [0.3]
    rep = analysis.face_report(c, two.tri_face, analysis.tri_areas(two.verts, two.tris), "clearance")
    assert rep["faces"] == {"bad": 2, "plain": 10}
    rep["least"] = 0.3
    assert analysis.summary("clearance", rep) == "⚠ Too tight: 2 faces; Clear: 10 faces; narrowest 0.3 mm"
    c, _d = analysis.measure("clearance", two.verts, two.tris, 0.2)
    assert not (c == "bad").any()
    # a slot in one body counts too
    slotted = build_mesh(Box(20, 10, 10) - Box(0.4, 10, 6))
    c, d = analysis.measure("clearance", slotted.verts, slotted.tris, 0.5)
    assert np.nanmin(d) == pytest.approx(0.4) and (c == "bad").sum() > 0


def test_the_tool_measures_thickness_and_clearance(w):
    tool = w.analysis_tool
    assert w.analyse("thickness")
    assert tool.report["faces"] == {"good": 6} and tool.report["least"] is None  # (a 10 mm cube)
    w.tool_bar.set_values({"angle": 12.0})
    assert tool.report["faces"] == {"bad": 6} and tool.report["least"] == pytest.approx(10)
    assert "Thinnest: 10 mm" in tool.key.text() and "thinnest 10 mm" in w.statusBar().currentMessage()
    kept = tool._measured
    w.tool_bar.set_values({"angle": 11.0})  # (a smaller limit: measured already)
    assert tool._measured is kept
    w._settle_session()
    assert w.view.analysis is None and tool.settings["thickness"][1] == 11.0
    assert w.analyse("clearance") and tool.report["faces"] == {"plain": 6}
    w._cancel_session()
    assert w.thickness_action in w.ribbon.groups[("model", "Inspect")].menu().actions()
