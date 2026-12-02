"""Moving, turning and scaling sketch items; linear and circular sketch patterns."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import sketch_transform as st
from rcad.sketch import Constraint, Sketch, standard_plane

RECT = {("l", i) for i in range(4)}


def rect(dims=True):
    s = Sketch(standard_plane("XY"))
    s.add_rect(0, 0, 10, 5)  # corners 0 (0,0), 1 (10,0), 2 (10,5), 3 (0,5)
    if dims:
        s.constraints += [Constraint("distance", [0, 1], 10.0), Constraint("distance", [0, 3], 5.0),
                          Constraint("fixed", [0])]
    assert s.solve()
    return s


def hole_on_a_ring():
    """A fixed centre and a Ø6 circle 20 to its right."""
    s = Sketch(standard_plane("XY"))
    c = s.add_point(0, 0)
    h = s.add_circle(s.add_point(20, 0), 3)
    s.constraints += [Constraint("fixed", [c]), Constraint("diameter", [h], 6.0),
                      Constraint("distance", [c, 1], 20.0), Constraint("phorizontal", [c, 1])]
    assert s.solve() and s.status == "fully constrained"
    return s


def rounded(pts):
    return [tuple(round(x, 6) + 0.0 for x in p) for p in pts]


# -- move, rotate, scale

def test_move_turn_and_scale_keep_what_still_holds():
    s = rect()
    assert st.transform(s, RECT, dx=5, dy=1) == []
    assert s.solve() and rounded(s.points) == [(5, 1), (15, 1), (15, 6), (5, 6)]  # the fixed point went too
    s = rect()
    st.transform(s, RECT, scale=2, centre=(0, 0))
    assert s.solve() and rounded(s.points) == [(0, 0), (20, 0), (20, 10), (0, 10)]
    assert [c.value for c in s.constraints if c.kind == "distance"] == [20, 10]  # dimensions scale too
    s = rect()
    st.transform(s, RECT, angle=90, centre=(0, 0))  # a quarter turn: horizontal and vertical swap
    assert s.solve() and rounded(s.points) == [(0, 0), (0, 10), (-5, 10), (-5, 0)]
    s = rect()
    dropped = st.transform(s, RECT, angle=30, centre=(0, 0))
    assert sorted(dropped) == ["horizontal"] * 2 + ["vertical"] * 2 and s.solve()
    assert math.degrees(math.atan2(*reversed(s.points[1]))) == pytest.approx(30)


def test_a_scaled_formula_keeps_following_its_variable():
    s = Sketch(standard_plane("XY"))
    s.variables = {"r": 4.0}
    h = s.add_circle(s.add_point(0, 0), 4)
    s.constraints.append(Constraint("diameter", [h], 8.0, expression="r*2"))
    st.transform(s, {("c", h)}, scale=1.5)
    assert s.solve() and s.circles[0][1] == pytest.approx(6)
    s.variables = {"r": 2.0}
    assert s.solve() and s.circles[0][1] == pytest.approx(3)


# -- patterns

def test_a_linear_pattern_follows_the_original_and_its_spacing():
    s = rect()
    dim = st.linear_pattern(s, RECT, 3, 20.0)
    assert s.solve() and s.status == "fully constrained" and len(s.profile_faces()) == 3
    s.constraints[4].value = 8  # the original's width (after the rectangle's four H/V marks)
    s.constraints[dim].value = 25  # the spacing
    assert s.solve()
    assert rounded(s.points[8:12]) == [(50, 0), (58, 0), (58, 5), (50, 5)]
    assert s.construction == {("l", 8)}  # the dashed line (after the first copy) that carries the spacing


def test_a_slanted_linear_pattern():
    s = rect()
    st.linear_pattern(s, RECT, 2, 10.0, direction=45)
    assert s.solve()
    r = 10 / math.sqrt(2)
    assert rounded(s.points[4:6]) == rounded([(r, r), (10 + r, r)])


def test_a_circular_pattern_round_a_point():
    s = hole_on_a_ring()
    dim = st.circular_pattern(s, {("c", 0)}, 6, 360, centre=0)
    assert s.solve() and s.status == "fully constrained"
    angles = sorted(round(math.degrees(math.atan2(v, u)) % 360, 6) for u, v in s.points[1:] if math.hypot(u, v) > 1)
    assert angles == [0, 60, 120, 180, 240, 300]
    s.constraints[1].value = 10  # the original's Ø
    s.constraints[2].value = 30  # its distance from the centre
    s.constraints[dim].value = 30  # the step
    assert s.solve()
    assert [r for _c, r in s.circles] == pytest.approx([5] * 6)
    assert [math.dist(s.points[c], (0, 0)) for c, _r in s.circles] == pytest.approx([30] * 6)


def test_a_part_turn_two_opposite_and_errors():
    s = hole_on_a_ring()
    st.circular_pattern(s, {("c", 0)}, 3, 90, centre=0)  # over a quarter turn: 0, 45, 90
    assert s.solve()
    assert [round(math.degrees(math.atan2(s.points[c][1], s.points[c][0])), 6) for c, _ in s.circles] == [0, 45, 90]
    s = hole_on_a_ring()
    assert st.circular_pattern(s, {("c", 0)}, 2, 360, centre=0) == -1  # half a turn: no angle to set
    assert s.solve() and rounded([s.points[c] for c, _ in s.circles]) == [(20, 0), (-20, 0)]
    s.constraints[2].value = 25
    assert s.solve() and rounded([s.points[c] for c, _ in s.circles]) == [(25, 0), (-25, 0)]
    with pytest.raises(st.TransformError, match="2 to"):
        st.linear_pattern(rect(), RECT, 1, 5.0)
    with pytest.raises(st.TransformError, match="spacing"):
        st.linear_pattern(rect(), RECT, 3, 0.0)
    with pytest.raises(st.TransformError, match="land on each other"):
        st.circular_pattern(hole_on_a_ring(), {("c", 0)}, 2, 1e-9, centre=0)


def test_deleting_a_copy_keeps_the_sketch_solvable():
    s = rect()
    st.linear_pattern(s, RECT, 3, 20.0)
    for li in (11, 10, 9, 8):  # the last copy's lines, then its points
        s.delete("l", li)
    for p in (11, 10, 9, 8):
        s.delete("p", p)
    assert s.solve() and len(s.profile_faces()) == 2


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.new_sketch()
    return w


def test_move_in_the_bar_and_cancel(win):
    w = win
    sk = w.sketch
    sk.add_rect(0, 0, 10, 5)
    sk.solve()
    w.view.sketch_sel = set(RECT)
    w.move_sketch_selection()
    bar = w.tool_bar
    assert bar.active and list(bar.fields) == ["dx", "dy", "angle", "scale"]
    bar.fields["dx"].setText("7")
    bar.fields["scale"].setText("200%")
    assert rounded(w.sketch.points) == [(2, -2.5), (22, -2.5), (22, 7.5), (2, 7.5)]
    bar.cancel()
    assert rounded(w.sketch.points) == [(0, 0), (10, 0), (10, 5), (0, 5)]
    w.view.sketch_sel = set(RECT)
    w.move_sketch_selection()
    w.tool_bar.fields["angle"].setText("90")
    w.tool_bar.finish()
    assert rounded(w.sketch.points) == [(7.5, -2.5), (7.5, 7.5), (2.5, 7.5), (2.5, -2.5)]
    w.undo()
    assert rounded(w.sketch.points) == [(0, 0), (10, 0), (10, 5), (0, 5)]


def test_a_move_held_back_by_the_rest_of_the_sketch(win):
    w = win
    sk = w.sketch
    a, b, c = sk.add_point(0, 0), sk.add_point(10, 0), sk.add_point(20, 0)
    sk.add_line(a, b), sk.add_line(b, c)
    sk.constraints += [Constraint("fixed", [a]), Constraint("fixed", [c])]
    sk.solve()
    w.view.sketch_sel = {("l", 0)}
    w.move_sketch_selection()
    w.tool_bar.fields["dy"].setText("3")
    assert w.tool_bar.tick.isEnabled()
    assert rounded(w.sketch.points) == [(0, 3), (10, 3), (20, 0)]  # a fixed point goes with what moves
    w.tool_bar.cancel()
    sk = w.sketch
    sk.constraints.append(Constraint("distance", [b, c], 10.0))  # b is measured from c, which stays
    sk.solve()
    w.view.sketch_sel = {("l", 0)}
    w.move_sketch_selection()
    w.tool_bar.fields["dy"].setText("3")
    assert not w.tool_bar.tick.isEnabled() and "Held back" in w.tool_bar.error_label.text()
    w.tool_bar.cancel()
    assert rounded(w.sketch.points) == [(0, 0), (10, 0), (20, 0)]


def test_pattern_in_the_bar(win):
    w = win
    sk = w.sketch
    centre = sk.add_point(0, 0)
    sk.add_circle(sk.add_point(20, 0), 3)
    sk.solve()
    w.view.sketch_sel = {("c", 0), ("p", centre)}  # a circle and the point to turn it round
    w.pattern_sketch_selection()
    bar = w.tool_bar
    assert bar.choices["type"][1].current == "circular"
    assert not bar.fields["spacing"].isVisibleTo(bar) and bar.fields["total"].isVisibleTo(bar)
    bar.fields["count"].setText("4")
    assert len(w.sketch.circles) == 4
    bar.finish()
    assert w._last_pattern["count"] == 4 and w._last_pattern["type"] == "circular"
    assert len(w.sketch.profile_faces()) == 4
    w.view.sketch_sel = {("c", 0)}
    w.pattern_sketch_selection()
    w.tool_bar._cycle("type")  # to Linear
    assert w.tool_bar.fields["spacing"].isVisibleTo(w.tool_bar)
    w.tool_bar.fields["count"].setText("2")
    w.tool_bar.fields["spacing"].setText("8")
    assert w.tool_bar.error_label.text() == "" and len(w.sketch.circles) == 5
    w.tool_bar.finish()
