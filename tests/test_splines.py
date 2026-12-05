"""Splines in sketches: smooth curves through points that bound regions, follow a line they leave,
are drawn with the Spline tool, move and pattern with the rest, and go to and from DXF and SVG."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import drawing_import, dxf
from rcad.sketch import Constraint, Sketch, standard_plane
from rcad.sketch_transform import linear_pattern, transform


def sketch():
    return Sketch(standard_plane("XY"))


def d_shape():
    """A 20 mm line along u, closed by a spline bulging up through (10, 15)."""
    sk = sketch()
    a, b, c = sk.add_point(0, 0), sk.add_point(20, 0), sk.add_point(10, 15)
    sk.add_line(a, b)
    sk.add_spline([b, c, a])
    sk.solve()
    return sk


def heading(sk, i, end):
    e = sk.spline_edge(i)
    t = e.tangent_at(end)
    return np.round([t.X, t.Y], 6)


# -- the curve

def test_a_spline_closes_a_region_and_extrudes():
    sk = d_shape()
    (region,) = sk.regions()
    assert region.face.area == pytest.approx(200)  # through three points it is a parabola: 2/3 of 20 x 15
    solid = sk.solid(5.0)
    assert solid.volume == pytest.approx(region.face.area * 5, rel=1e-6)
    sk.set_construction([("s", 0)], True)
    assert sk.regions() == []
    loop = sketch()
    pts = [loop.add_point(*q) for q in [(0, 0), (10, 0), (10, 10), (0, 10)]]
    i = loop.add_spline(pts + [pts[0]])
    assert loop.spline_closed(i) and len(loop.regions()) == 1
    with pytest.raises(ValueError):
        loop.add_spline([pts[0], pts[0]])


def test_a_tangent_line_steers_the_end():
    sk = d_shape()
    free = heading(sk, 0, 0)
    sk.constraints.append(Constraint("tangent_spline", [0, 0]))
    assert sk.solve()
    assert list(heading(sk, 0, 0)) == [1, 0]  # leaves b along the line, on past its end
    assert list(heading(sk, 0, 1)) == [1, 0]  # and arrives at a along it too
    assert list(free) != [1, 0]
    sk.points[2] = [10.0, 30.0]  # the curve changes with its points; the region follows
    sk.version += 1
    assert sk.regions()[0].face.area > 400


def test_deleting_points_and_saving():
    sk = d_shape()
    sk.constraints.append(Constraint("tangent_spline", [0, 0]))
    again = Sketch.from_dict(sk.to_dict())
    assert again.splines == [(1, 2, 0)] and again.regions()[0].face.area == pytest.approx(sk.regions()[0].face.area)
    assert "splines" not in sketch().to_dict()
    sk.delete("p", 2)  # a point it runs through: still a spline from b to a (now on the line)
    assert sk.splines == [(1, 0)] and len(sk.points) == 2
    sk.delete("s", 0)
    assert sk.splines == [] and sk.constraints == []
    sk2 = d_shape()
    sk2.delete("p", 0)  # its end and the line's: both go
    assert sk2.splines == [(0, 1)] and sk2.lines == []


def test_moved_scaled_and_patterned():
    sk = d_shape()
    transform(sk, {("s", 0), ("l", 0)}, dx=5, scale=2)
    assert sk.points[2] == pytest.approx([15, 22.5])  # twice as far from the middle (10, 7.5), then 5 along
    sk2 = d_shape()
    linear_pattern(sk2, {("s", 0), ("l", 0)}, 3, 30.0)
    assert len(sk2.splines) == 3 and sk2.solve() and len(sk2.regions()) == 3


# -- in and out of files

def test_dxf_out_and_back(tmp_path):
    sk = d_shape()
    sk.constraints.append(Constraint("tangent_spline", [0, 0]))
    sk.set_construction([("l", 0)], True)
    path = str(tmp_path / "d.dxf")
    assert dxf.write(sk, path)["splines"] == 1
    d = drawing_import.read(path)
    assert d.splines == [([(20.0, 0.0), (10.0, 15.0), (0.0, 0.0)], False)] and d.approximated == 0
    again = sketch()
    drawing_import.place(again, d)
    assert again.splines == [(1, 2, 0)] and again.is_construction("l", 0)


def test_svg_curves_come_in_as_splines(tmp_path):
    path = tmp_path / "curves.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" viewBox="0 0 100 50">'
                    '<ellipse cx="50" cy="25" rx="20" ry="10"/>'
                    '<path d="M 0 0 C 10 10 20 -10 30 0 L 30 10"/></svg>')
    d = drawing_import.read(str(path))
    assert d.approximated == 0 and len(d.splines) == 2 and len(d.lines) == 1
    sk = sketch()
    drawing_import.place(sk, d)
    loops = [i for i in range(len(sk.splines)) if sk.spline_closed(i)]
    assert len(loops) == 1 and sk.solve()
    (region,) = sk.regions()
    assert region.face.area == pytest.approx(math.pi * 20 * 10, rel=1e-3)
    along = sk.spline_polyline(loops[0], 400)
    assert max(abs(((u - 50) / 20) ** 2 + ((v + 25) / 10) ** 2 - 1) for u, v in along) < 0.01


# -- the tool

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.new_sketch()
    return win


def click(w, uv, pi=None):
    w._push_sketch_undo()
    w.sketcher._draw_at(pi, uv)


def test_drawing_finishing_and_undo(w):
    w.set_tool("spline")
    for uv in [(0, 0), (10, 10), (20, 0)]:
        click(w, uv)
    sk = w.sketch
    assert sk.splines == [] and len(sk.points) == 3 and w.pending is not None
    w.sketcher._show_draw_preview((30, 5), None, None)
    assert len(w.view.preview[0]) > 10  # the curve through the points and the pointer
    click(w, (20, 0), pi=2)  # the last point again (a double-click): finished
    assert sk.splines == [(0, 1, 2)] and w.pending is None and w.tool == "spline"
    for uv in [(0, 20), (10, 30), (20, 20)]:
        click(w, uv)
    click(w, (0, 20), pi=3)  # back to the first: a loop
    assert sk.splines[-1] == (3, 4, 5, 3) and sk.spline_closed(1) and len(sk.regions()) == 1
    click(w, (50, 50))
    w.cancel()  # Esc with one point: nothing kept
    assert len(sk.points) == 6 and len(sk.splines) == 2
    w.undo()  # the abandoned point
    w.undo()  # the loop
    assert w.sketch.splines == [(0, 1, 2)]


def test_off_a_line_it_carries_on_along_it_and_enter_finishes(w):
    sk = w.sketch
    a, b = sk.add_point(0, 0), sk.add_point(10, 0)
    sk.add_line(a, b)
    w.set_tool("spline")
    click(w, (10, 0), pi=b)
    click(w, (20, 10))
    w.finish_spline()  # Enter
    assert sk.splines == [(b, 2)] and sk.constraints[-1] == Constraint("tangent_spline", [0, 0])
    assert list(heading(sk, 0, 0)) == [1, 0]
    w.set_tool("select")
    w.view.sketch_sel = {("l", 0), ("s", 0)}
    assert w.constraint_editor.quick_kinds([], [0], [], [], [0]) == ["tangent"]
    assert w.sketcher.chain(("s", 0)) == {("l", 0), ("s", 0)}
    sk.constraints.pop()
    w.add_constraint("tangent")  # the same, picked by hand
    assert sk.constraints[-1].kind == "tangent_spline"
    w.view.sketch_sel = {("s", 0)}
    w.delete_selection()
    assert sk.splines == [] and not any(c.kind == "tangent_spline" for c in sk.constraints)


def test_switching_tools_keeps_the_spline(w):
    w.set_tool("spline")
    click(w, (0, 0))
    click(w, (5, 5))
    w.set_tool("line")
    assert w.sketch.splines == [(0, 1)] and w.pending is None
