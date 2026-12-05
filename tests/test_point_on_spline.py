"""Holding a point on a spline: the constraint (solved by holding the point on the spline's tangent
and solving again until it is on the curve), the button, drawing onto a spline, and trimming."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, nearest_on_edge, standard_plane
from rcad.snapping import find_snap
from rcad.trim import piece_at, split, split_spots, trim


def arch():
    sk = Sketch(standard_plane("XY"))
    sk.add_spline([sk.add_point(*q) for q in [(0, 0), (10, 10), (20, 0)]])
    return sk


def _off(sk, p, i=0):
    return nearest_on_edge(sk.spline_edge(i), sk.points[p])[2]


def test_the_point_goes_onto_the_spline_and_follows_it():
    sk = arch()
    p = sk.add_point(5, 3)
    sk.constraints.append(Constraint("point_on_spline", [p, 0]))
    assert sk.solve() and _off(sk, p) < 1e-6
    assert sk.status == "7 DOF"  # four points, less one: it can still slide along
    sk.points[1] = [10.0, 20.0]  # the spline rises: the point comes with it
    assert sk.solve() and _off(sk, p) < 1e-6 and sk.points[p][1] > 4.5
    sk.constraints.append(Constraint("pvertical", [p, 1]))  # then it can't slide: straight under the top
    sk.constraints.append(Constraint("fixed", [0]))
    sk.constraints.append(Constraint("fixed", [1]))
    sk.constraints.append(Constraint("fixed", [2]))
    assert sk.solve() and sk.points[p] == pytest.approx([10, 20], abs=1e-6) and sk.status == "fully constrained"


def test_one_that_cannot_hold_fails_and_leaves_the_sketch_alone():
    sk = arch()
    p = sk.add_point(10, -5)
    sk.constraints += [Constraint("fixed", [i]) for i in range(4)]
    before = [list(q) for q in sk.points]
    sk.constraints.append(Constraint("point_on_spline", [p, 0]))
    assert not sk.solve() and sk.points == before
    with pytest.raises(ValueError, match="runs through"):
        sk.constraints[-1] = Constraint("point_on_spline", [1, 0])
        sk.solve()


def test_past_an_open_end_it_stays_at_the_end():
    sk = arch()
    p = sk.add_point(-6, -8)
    sk.constraints.append(Constraint("point_on_spline", [p, 0]))
    assert sk.solve() and _off(sk, p) < 1e-6 and sk.status == "7 DOF"


def test_kept_through_a_file_and_drawing_onto_a_spline_holds():
    sk = arch()
    q = sk.spline_polyline(0, 11)[3]
    snap = find_snap(sk, (q[0] + 0.1, q[1] - 0.1), 0.5)
    assert snap.kind == "on_spline" and snap.describe(sk) == "on spline"
    p = sk.add_point(*snap.uv)
    assert snap.constraints(p) == [Constraint("point_on_spline", [p, 0])]
    sk.constraints += snap.constraints(p)
    again = Sketch.from_dict(sk.to_dict())
    assert again.constraints[-1] == Constraint("point_on_spline", [p, 0]) and again.solve()


def test_trimming_or_splitting_keeps_it_on_its_piece():
    sk = arch()
    sk.add_line(sk.add_point(14, -5), sk.add_point(14, 15))  # crosses the arch's right side
    p = sk.add_point(4, 6)
    sk.constraints.append(Constraint("point_on_spline", [p, 0]))
    assert sk.solve()
    res = trim(sk, piece_at(sk, sk.spline_polyline(0, 41)[-3], 0.5))  # the end right of the line goes
    assert "point_on_spline" not in res.dropped
    (hold,) = [c for c in sk.constraints if c.kind == "point_on_spline"]
    assert sk.points[hold.refs[0]] == pytest.approx([4, 6], abs=1.0)  # (renumbered: the same point)
    assert sk.solve() and _off(sk, hold.refs[0], hold.refs[1]) < 1e-6
    sk2 = arch()
    p2 = sk2.add_point(16, 6)
    sk2.constraints.append(Constraint("point_on_spline", [p2, 0]))
    assert sk2.solve()
    kind, i, at = split_spots(sk2, (10.0, 10.0), 0.5)
    split(sk2, kind, i, at)
    (hold,) = [c for c in sk2.constraints if c.kind == "point_on_spline"]
    assert len(sk2.splines) == 2 and sk2.solve() and _off(sk2, hold.refs[0], hold.refs[1]) < 1e-6
    assert sk2.spline_polyline(hold.refs[1], 5)[-1][0] > 15  # the right-hand piece


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.new_sketch()
    return win


def test_the_button(w):
    s = arch()
    w.sketch.points, w.sketch.splines = s.points, s.splines
    p = w.sketch.add_point(6, 4)
    w.set_tool("select")
    assert w.constraint_editor.quick_kinds([p], [], [], [], [0]) == ["point_on_spline"]
    assert w.constraint_editor.quick_kinds([1], [], [], [], [0]) == []  # its own point
    w.view.sketch_sel = {("p", p), ("s", 0)}
    w.add_constraint("point_on_spline")
    assert w.sketch.constraints[-1] == Constraint("point_on_spline", [p, 0]) and _off(w.sketch, p) < 1e-6
    assert w.CONSTRAINT_LABELS["point_on_spline"] == "Point on spline"
