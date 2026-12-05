import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import sketch_shapes as ss
from rcad.sketch import Constraint, Sketch, standard_plane


def rect(dims=False):
    s = Sketch(standard_plane("XY"))
    s.add_rect(0, 0, 40, 30)  # corners 0 (0,0), 1 (40,0), 2 (40,30), 3 (0,30)
    if dims:
        s.constraints += [Constraint("distance", [0, 1], 40.0), Constraint("distance", [0, 3], 30.0),
                          Constraint("fixed", [0])]
    return s


def area(s):
    (face,) = s.profile_faces()
    return face.area


# -- fillet

def test_a_fillet_rounds_a_corner_with_a_tangent_arc():
    s = rect()
    dim = ss.fillet(s, 2, 5)
    assert s.solve()
    assert s.constraints[dim].kind == "radius" and s.constraints[dim].value == 5
    assert len(s.points) == 6 and len(s.arcs) == 1  # the sharp corner is gone; two ends and a centre
    (cu, cv), r, a0, sweep = s.arc_geometry(0)
    assert (cu, cv, r) == pytest.approx((35, 25, 5)) and sweep == pytest.approx(math.pi / 2)
    assert area(s) == pytest.approx(1200 - 25 * (1 - math.pi / 4))
    assert sorted(k.kind for k in s.constraints).count("tangent") == 2


def test_the_radius_stays_a_dimension_and_tangency_holds():
    s = rect(dims=True)
    dim = ss.fillet(s, 2, 5)
    s.constraints[dim].value = 12
    s.version += 1
    assert s.solve() and s.status == "fully constrained"
    assert area(s) == pytest.approx(1200 - 144 * (1 - math.pi / 4))


def test_an_acute_corner_and_a_corner_that_is_dimensioned():
    s = Sketch(standard_plane("XY"))
    a, b, c = s.add_point(0, 0), s.add_point(40, 0), s.add_point(0, 30)
    s.add_line(a, b), s.add_line(b, c), s.add_line(c, a)
    s.constraints.append(Constraint("distance", [b, c], 50.0))  # the corner being rounded is measured
    ss.fillet(s, b, 3)
    assert s.solve()
    assert b < len(s.points) and [k.kind for k in s.constraints].count("point_on_line") == 2  # kept, on both lines
    assert math.dist(s.points[b], (40, 0)) == pytest.approx(0, abs=1e-6)
    (cu, cv), r, _, _ = s.arc_geometry(0)
    assert r == pytest.approx(3) and cv == pytest.approx(3)  # touching the bottom line


def test_what_cant_be_rounded():
    s = rect()
    with pytest.raises(ValueError, match=r"too big for these lines \(at most 30 mm\)"):
        ss.fillet(s, 2, 31)
    p = Sketch(standard_plane("XY"))
    a, b, c = p.add_point(0, 0), p.add_point(10, 0), p.add_point(20, 0)
    p.add_line(a, b), p.add_line(b, c)
    with pytest.raises(ValueError, match="in line"):
        ss.fillet(p, b, 1)
    with pytest.raises(ValueError, match="exactly two lines"):
        ss.fillet(p, a, 1)


# -- polygon

def test_a_polygon_is_regular_and_stays_regular():
    s = Sketch(standard_plane("XY"))
    c = s.add_point(0, 0)
    circle, pts = ss.polygon(s, c, (10, 0), 6)
    assert s.solve() and len(s.lines) == 6 and s.is_construction("c", circle)
    assert area(s) == pytest.approx(3 * math.sqrt(3) / 2 * 100)
    s.constraints.append(Constraint("diameter", [circle], 30.0))  # sized across the corners
    s.version += 1
    assert s.solve()
    sides = [math.dist(s.points[a], s.points[b]) for a, b in s.lines]
    assert sides == pytest.approx([15] * 6)
    with pytest.raises(ValueError, match="3 to 64"):
        ss.polygon(s, c, (10, 0), 2)


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.new_sketch()
    return w


def test_draw_a_polygon_with_typed_sides(win):
    w = win
    w.set_tool("polygon")
    w.sketcher._draw_at(None, (0.0, 0.0))  # the centre
    w.fields.boxes["N"].start_typing("8")
    w.sketcher._draw_at(None, (10.0, 0.0))  # a corner
    sk = w.sketch
    assert len(sk.lines) == 8 and w.tool == "select" and w.sketcher.polygon_sides == 8
    assert area(sk) == pytest.approx(2 * math.sqrt(2) * 100)
    assert w.fields.post and list(w.fields.boxes) == ["D"]  # its Ø box resizes it


def test_fillet_a_selected_corner_and_type_its_radius(win):
    w = win
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.solve()
    w.view.sketch_sel = {("p", 2)}
    w.sketch_fillet()
    bar = w.tool_bar
    assert bar.active and len(w.sketch.arcs) == 1 and w.sketch.arc_geometry(0)[1] == pytest.approx(2)
    bar.fields["value"].setText("6")
    assert w.sketch.arc_geometry(0)[1] == pytest.approx(6)
    bar.finish()
    w.set_tool("fillet")  # the tool: click a corner (here: the one at the origin)
    w.sketcher._fillet_corner(0)
    assert len(w.sketch.arcs) == 2 and w.sketch.arc_geometry(1)[1] == pytest.approx(6)  # the last radius
    w.tool_bar.cancel()
    w.undo()
    assert len(w.sketch.arcs) == 1


def test_a_radius_too_big_for_its_lines_is_refused(win):
    w = win
    sk = w.sketch
    sk.add_rect(0, 0, 40, 30)
    sk.constraints += [Constraint("distance", [0, 1], 40.0), Constraint("distance", [0, 3], 30.0),
                       Constraint("fixed", [0])]
    sk.solve()
    w.view.sketch_sel = {("p", 2)}
    w.sketch_fillet()
    bar = w.tool_bar
    bar.fields["value"].setText("10")
    bar.fields["value"].setText("35")  # past the far end of the 30 mm side
    assert not bar.tick.isEnabled() and w.sketch.arc_geometry(0)[1] == pytest.approx(10)
    assert len(sk.profile_faces()) == 1
