"""Sketch chamfer: corners bevelled by a line, the cut-back distances kept as dimensions from the
corner point; equal, two distances, or a distance and an angle; one corner or a whole outline."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import sketch_shapes
from rcad.sketch import Constraint, Sketch, standard_plane


def rect():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 20)  # points 0-3 from (0, 0) anticlockwise, lines 0-3 (line 0 along the bottom)
    assert sk.solve()
    return sk


def area(sk):
    return sum(r.face.area for r in sk.regions())


def test_a_corner_and_its_dimensions():
    sk = rect()
    sk.constraints.append(Constraint("fixed", [0]))
    d1, d2 = sketch_shapes.chamfer(sk, 0, 5.0, 3.0)
    assert sk.solve() and area(sk) == pytest.approx(800 - 7.5)
    assert sk.constraints[d1].value == 5 and sk.constraints[d1].refs[0] == 0  # from the corner, which stays
    assert sk.points[sk.constraints[d1].refs[1]] == pytest.approx([5, 0])  # along the flatter line
    assert sk.points[0] == pytest.approx([0, 0]) and not any(0 in ab for ab in sk.lines[:4])
    sk.constraints[d1].value = 8.0  # edited later: the bevel follows
    assert sk.solve() and area(sk) == pytest.approx(800 - 12)
    sk.points[1] = [50.0, 0.0]  # and the rectangle can still be dragged out: the corner stays put
    sk.version += 1
    assert sk.solve() and sk.points[0] == pytest.approx([0, 0])


def test_every_corner_of_an_outline_and_the_limits():
    sk = rect()
    for p in range(4):
        sketch_shapes.chamfer(sk, p, 8.0, 8.0)
    assert sk.solve() and area(sk) == pytest.approx(800 - 4 * 32)
    with pytest.raises(ValueError, match="too far"):  # two 10 mm cuts would leave nothing of a 20 mm side
        both = rect()
        sketch_shapes.chamfer(both, 1, 10.0, 10.0)
        sketch_shapes.chamfer(both, 2, 10.0, 10.0)
    with pytest.raises(ValueError, match="too far"):
        sketch_shapes.chamfer(rect(), 0, 25.0, 25.0)  # the 20 mm side is too short
    with pytest.raises(ValueError, match="exactly two lines"):
        sk2 = rect()
        sk2.add_line(0, sk2.add_point(-10, -10))
        sketch_shapes.chamfer(sk2, 0, 1.0, 1.0)
    assert sketch_shapes.chamfer_sizes(rect(), 0, 5.0, 45.0) == pytest.approx((5, 5))
    assert sketch_shapes.chamfer_sizes(rect(), 0, 5.0, 60.0)[1] == pytest.approx(5 * math.tan(math.radians(60)))
    with pytest.raises(ValueError, match="between 0° and 90°"):
        sketch_shapes.chamfer_sizes(rect(), 0, 5.0, 95.0)


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.new_sketch()
    win.sketch.add_rect(0, 0, 40, 20)
    win.sketcher.solve()
    return win


def test_a_whole_rectangle_in_the_settings_bar(w):
    w.view.sketch_sel = {("l", i) for i in range(4)}
    w._update_regions()
    assert "◸ Chamfer" in [t[0] for t in w._quick_spec()[3]]
    w.sketch_chamfer()
    bar = w.tool_bar
    assert bar.active and area(w.sketch) == pytest.approx(800 - 4 * 2)  # 2 mm, equal, previewed
    assert not bar.fields["d2"].isVisibleTo(bar) and not bar.fields["angle"].isVisibleTo(bar)
    bar.fields["d1"].setText("5")
    assert area(w.sketch) == pytest.approx(800 - 4 * 12.5)
    bar._cycle("mode")  # two distances
    bar.fields["d2"].setText("3")
    assert area(w.sketch) == pytest.approx(800 - 4 * 7.5) and bar.fields["d2"].isVisibleTo(bar)
    bar.fields["d1"].setText("30")
    assert "too far" in (w._session.get("error") or "") and area(w.sketch) == pytest.approx(800)
    bar.fields["d1"].setText("5")
    bar.finish()
    assert not bar.active and len(w.sketch.lines) == 8 and "Bevelled 4 corners" in w.statusBar().currentMessage()
    w.undo()
    assert len(w.sketch.lines) == 4 and area(w.sketch) == pytest.approx(800)


def test_click_a_corner_with_the_tool_and_cancel(w):
    from test_trim import _xy
    w.view.camera.dist = 150
    w.view.sketch_sel = set()
    w.sketch_chamfer()  # nothing selected: the tool
    assert w.tool == "chamfer"
    w.on_click(*_xy(w, (40, 20)), Qt.LeftButton, Qt.NoModifier)
    bar = w.tool_bar
    assert bar.active and len(w.sketch.lines) == 5
    while bar.choices["mode"][1].current != "angle":
        bar._cycle("mode")
    bar.fields["angle"].setText("30")
    a, b = w.sketch.lines[4]
    cut = np.subtract(w.sketch.points[b], w.sketch.points[a])
    # 30° off the flatter of the corner's lines (the top)
    assert math.degrees(math.atan2(abs(cut[1]), abs(cut[0]))) == pytest.approx(30)
    bar._cycle("swap")  # off the upright side instead: 60° off the top
    a, b = w.sketch.lines[4]
    cut = np.subtract(w.sketch.points[b], w.sketch.points[a])
    assert math.degrees(math.atan2(abs(cut[1]), abs(cut[0]))) == pytest.approx(60)
    bar.cancel()
    assert len(w.sketch.lines) == 4 and w.tool == "chamfer"


def test_the_tools_are_objects_of_their_own_and_remember_their_settings(w):
    from rcad.chamfer_tool import ChamferTool
    from rcad.spline_tool import SplineTool
    from rcad.split_tool import SplitTool
    assert isinstance(w.chamfer_tool, ChamferTool) and w.chamfer_tool.win is w
    assert isinstance(w.spline_tool, SplineTool) and not w.spline_tool.drawing
    assert isinstance(w.split_tool, SplitTool)
    assert not any(c.__name__.endswith("ToolMixin") for c in type(w).__mro__)
    w.view.sketch_sel = {("p", 0)}
    w.sketch_chamfer()
    w.tool_bar.fields["d1"].setText("4")
    w.tool_bar.finish()
    assert w.chamfer_tool.last["d1"] == 4.0  # the next chamfer starts from it
    w.view.sketch_sel = {("p", 2)}
    w.sketch_chamfer()
    assert w.tool_bar.values()["d1"] == 4.0
    w.tool_bar.cancel()
