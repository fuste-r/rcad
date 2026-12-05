"""Split: break sketch curves into pieces (keeping all of them) where other curves cross, or at a
clicked spot; the pieces stay in line or on one circle. And an offset circle keeps its distance."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.offset import offset
from rcad.sketch import Constraint, Sketch, nearest_on_edge, standard_plane
from rcad.trim import split, split_everywhere, split_spots

from test_trim import _xy


def sketch():
    return Sketch(standard_plane("XY"))


def _do(sk, kind, i, at):
    """Split the way the tool does: the holding constraints go in one by one, refused ones dropped."""
    result = split(sk, kind, i, at)
    for c in result.keep:
        sk.constraints.append(c)
        if not sk.solve():
            sk.constraints.pop()
    assert sk.solve(), sk.status
    return result


def cross():
    """A 30 mm line along u (line 0) crossed at u = 10 and u = 20 by two upright lines."""
    sk = sketch()
    sk.add_line(sk.add_point(0, 0), sk.add_point(30, 0))
    sk.add_line(sk.add_point(10, -5), sk.add_point(10, 5))
    sk.add_line(sk.add_point(20, -5), sk.add_point(20, 5))
    assert sk.solve()
    return sk


def _collinear(sk, lines):
    pts = np.array([sk.points[p] for i in lines for p in sk.lines[i]])
    d = pts[-1] - pts[0]
    return max(abs(d[0] * (q[1] - pts[0][1]) - d[1] * (q[0] - pts[0][0])) for q in pts) / np.linalg.norm(d) < 1e-6


# -- lines

def test_a_line_splits_where_others_cross_and_stays_straight():
    sk = cross()
    dof = (sk.solve(), sk.dof)[1]
    at = split_everywhere(sk, "l", 0)
    assert [c.uv for c in at] == [pytest.approx((10, 0)), pytest.approx((20, 0))]
    _do(sk, "l", 0, at)
    pieces = [i for i, (a, b) in enumerate(sk.lines) if sk.points[a][1] == pytest.approx(0)
              and sk.points[b][1] == pytest.approx(0)]
    assert len(sk.lines) == 5 and len(pieces) == 3
    assert sorted(round(math.dist(*(sk.points[p] for p in sk.lines[i])), 6) for i in pieces) == [10, 10, 10]
    assert sk.dof == dof  # held on the lines that cross and in line: nothing new to move
    sk.constraints.append(Constraint("angle", [1, 0], 60.0))  # turn the first piece: the rest follow it
    assert sk.solve() and _collinear(sk, pieces)


def test_a_click_splits_at_a_crossing_nearby_or_just_there():
    sk = cross()
    kind, i, at = split_spots(sk, (10.3, 0.1), 0.5)
    assert (kind, i) == ("l", 0) and at[0].uv == pytest.approx((10, 0)) and at[0].cutter == ("l", 1)
    kind, i, at = split_spots(sk, (25, 0.2), 0.5)
    assert at[0].uv == pytest.approx((25, 0)) and at[0].cutter is None
    _do(sk, kind, i, at)
    a, b = sk.lines[0]
    assert sk.points[b] == pytest.approx([25, 0]) and len(sk.lines) == 4
    with pytest.raises(ValueError, match="its end"):
        split_spots(sk, (0.01, 0), 0.5)
    assert split_spots(sk, (50, 50), 0.5) is None


def test_tangents_at_the_far_end_move_to_the_last_piece():
    sk = sketch()
    a, b = sk.add_point(0, 0), sk.add_point(20, 0)
    sk.add_line(a, b)
    c, e = sk.add_point(20, 5), sk.add_point(25, 5)
    sk.add_arc(c, b, e)
    sk.constraints.append(Constraint("tangent", [0, 0]))
    sk.add_line(sk.add_point(10, -5), sk.add_point(10, 5))
    assert sk.solve()
    _do(sk, "l", 0, split_everywhere(sk, "l", 0))
    t = next(c for c in sk.constraints if c.kind == "tangent")
    assert b in sk.lines[t.refs[0]] and t.refs[0] != 0


# -- arcs and circles

def test_an_arc_splits_into_arcs_on_one_circle():
    sk = sketch()
    c = sk.add_point(0, 0)
    sk.add_arc(c, sk.add_point(10, 0), sk.add_point(-10, 0))  # the top half
    sk.constraints.append(Constraint("radius", [0], 10.0))
    sk.add_line(sk.add_point(0, 0), sk.add_point(0, 15))
    assert sk.solve()
    _do(sk, "a", 0, split_everywhere(sk, "a", 0))
    assert len(sk.arcs) == 2 and sk.arcs[0][2] == sk.arcs[1][1]
    sk.constraints[0].value = 12.0  # one radius: both pieces follow
    assert sk.solve()
    assert all(math.dist(sk.points[c], sk.points[p]) == pytest.approx(12) for arc in sk.arcs for p in arc[1:])


def test_a_circle_splits_at_its_crossings_into_a_ring_of_arcs():
    sk = sketch()
    c = sk.add_point(0, 0)
    sk.add_circle(c, 10)
    sk.constraints += [Constraint("diameter", [0], 20.0), Constraint("fixed", [c])]
    sk.add_line(sk.add_point(-20, 0), sk.add_point(20, 0))
    sk.add_line(sk.add_point(0, -20), sk.add_point(0, 20))
    assert sk.solve()
    dof = sk.dof
    _do(sk, "c", 0, split_everywhere(sk, "c", 0))
    assert sk.circles == [] and len(sk.arcs) == 4
    assert [c.kind for c in sk.constraints if c.kind == "radius"] == ["radius"]
    assert sk.dof == dof and sk.status == f"{dof} DOF"  # (a ring of arcs repeats one hold: counted right)
    sk.lines = []
    sk.version += 1
    (region,) = sk.regions()
    assert region.face.area == pytest.approx(math.pi * 100, rel=1e-6)


def test_a_circle_crossed_once_or_not_at_all_stays_whole():
    sk = sketch()
    sk.add_circle(sk.add_point(0, 0), 10)
    with pytest.raises(ValueError, match="nothing crosses"):
        split_everywhere(sk, "c", 0)
    sk.add_line(sk.add_point(0, 0), sk.add_point(0, 20))
    with pytest.raises(ValueError, match="two"):
        split_spots(sk, (10, 0), 0.5)


# -- splines

def test_splines_split_into_splines_that_follow_the_old_curve():
    sk = sketch()
    sk.add_spline([sk.add_point(*q) for q in [(0, 0), (10, 10), (20, 0)]])
    before = sk.spline_edge(0)
    kind, i, at = split_spots(sk, (5, 7.5), 0.5)  # (y = 10 - (x - 10)² / 10 at x = 5)
    _do(sk, kind, i, at)
    assert len(sk.splines) == 2 and sk.splines[0][-1] == sk.splines[1][0]
    for j in range(2):
        for u, v in sk.spline_polyline(j, 100):
            assert nearest_on_edge(before, (u, v))[2] < 2e-3
    loop = sketch()
    pts = [loop.add_point(*q) for q in [(0, 0), (10, -5), (20, 0), (10, 5)]]
    loop.add_spline(pts + [pts[0]])
    loop.add_line(loop.add_point(10, -10), loop.add_point(10, 10))
    assert loop.solve()
    _do(loop, "s", 0, split_everywhere(loop, "s", 0))
    assert len(loop.splines) == 2 and not any(loop.spline_closed(j) for j in range(2))


# -- an offset circle

def test_an_offset_circle_keeps_its_distance():
    sk = sketch()
    c = sk.add_point(0, 0)
    sk.add_circle(c, 10)
    sk.constraints += [Constraint("diameter", [0], 20.0), Constraint("fixed", [c])]
    res = offset(sk, [("c", 0)], 3)
    sk.constraints += res.keep
    assert sk.solve() and sk.status == "fully constrained"
    (gap,) = [x for x in sk.constraints if x.kind == "radius_gap"]
    assert gap.value == 3 and gap.group
    sk.constraints[0].value = 30.0  # the original grows: the offset stays 3 mm outside it
    assert sk.solve() and sk.circles[1][1] == pytest.approx(18)
    gap.value = 5.0
    assert sk.solve() and sk.circles[1][1] == pytest.approx(20)
    inside = offset(sk, [("c", 0)], 4, flip=True)
    sk.constraints += inside.keep
    assert sk.solve() and sk.circles[2][1] == pytest.approx(11)


# -- the tool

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
    win.view.camera.dist = 150
    s = cross()
    win.sketch.points, win.sketch.lines = s.points, s.lines
    win.sketch.solve()
    return win


def test_hover_marks_the_spot_and_a_click_splits(w):
    w.sketch_split()  # nothing selected: the tool
    assert w.tool == "split"
    w.on_hover(*_xy(w, (15, 0)))
    assert len(w.view.trim_preview) == 1
    w.on_click(*_xy(w, (15, 0)), Qt.LeftButton, Qt.NoModifier)
    assert len(w.sketch.lines) == 4 and w.statusBar().currentMessage().startswith("Split into 2 pieces")
    w.on_click(*_xy(w, (60, 40)), Qt.LeftButton, Qt.NoModifier)  # nothing there: no undo step
    w.undo()
    assert len(w.sketch.lines) == 3


def test_split_the_selection_everywhere_it_is_crossed(w):
    w.set_tool("select")
    w.view.sketch_sel = {("l", 0), ("l", 1)}
    _, _, _, more, _ = w._quick_spec()
    assert "⋮ Split" in [m[0] for m in more]
    w.sketch_split()
    assert len(w.sketch.lines) == 6  # line 0 in three, line 1 in two
    assert w.sketch.dof == 12
    w.undo()
    assert len(w.sketch.lines) == 3
    w.view.sketch_sel = {("l", 1), ("l", 2)}  # they don't cross each other, but line 0 crosses both
    w.sketch_split()
    assert len(w.sketch.lines) == 5


def test_a_circle_and_the_line_through_it_split_together(w):
    sk = w.sketch
    sk.add_circle(sk.add_point(15, 0), 3)  # on line 0, between the upright lines
    w.sketcher.solve()
    dof = sk.dof
    w.set_tool("select")
    w.view.sketch_sel = {("l", 0), ("c", 0)}
    w.sketch_split()
    assert len(sk.arcs) == 2 and len(sk.lines) == 7
    assert sk.dof == dof and sk.status == f"{dof} DOF"  # the crossings are the arcs' own ends: not held twice
    assert not any(c.kind in ("point_on_circle", "point_on_arc") for c in sk.constraints)
