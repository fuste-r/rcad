"""A line tangent to a circle or arc anywhere along it: the constraint, the Tangent button for a line
and a circle, and snapping a line's end to where it would touch a circle."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, standard_plane
from rcad.snapping import find_snap
from rcad.trim import piece_at, split, split_everywhere, trim


def _gap(sk, li, centre, r):
    """How far line li is from just touching a circle round `centre` of radius r."""
    (au, av), (bu, bv) = (sk.points[p] for p in sk.lines[li])
    cu, cv = sk.points[centre]
    du, dv = bu - au, bv - av
    return abs(abs(du * (cv - av) - dv * (cu - au)) / math.hypot(du, dv) - r)


def circle_and_line():
    sk = Sketch(standard_plane("XY"))
    c = sk.add_point(0, 0)
    sk.add_circle(c, 10)
    sk.add_line(sk.add_point(-20, 12), sk.add_point(20, 13))
    sk.constraints += [Constraint("fixed", [c]), Constraint("diameter", [0], 20.0)]
    return sk, c


def test_the_line_stays_touching_as_the_circle_changes():
    sk, c = circle_and_line()
    sk.constraints.append(Constraint("touch_circle", [0, 0]))
    assert sk.solve() and _gap(sk, 0, c, 10) < 1e-6
    sk.constraints[1].value = 30.0
    assert sk.solve() and _gap(sk, 0, c, 15) < 1e-6
    sk.constraints.append(Constraint("horizontal", [0]))
    assert sk.solve() and sk.points[1][1] == pytest.approx(15) and sk.status == "2 DOF"


def test_an_arc_too_and_trimming_or_splitting_the_circle_keeps_it():
    sk = Sketch(standard_plane("XY"))
    c = sk.add_point(0, 0)
    sk.add_arc(c, sk.add_point(10, 0), sk.add_point(-10, 0))
    sk.add_line(sk.add_point(-20, 11), sk.add_point(20, 11))
    sk.constraints += [Constraint("touch_arc", [0, 0]), Constraint("radius", [0], 8.0), Constraint("fixed", [c])]
    assert sk.solve() and _gap(sk, 0, c, 8) < 1e-6
    sk2, c2 = circle_and_line()
    sk2.constraints.append(Constraint("touch_circle", [0, 0]))
    sk2.add_line(sk2.add_point(0, -20), sk2.add_point(0, 20))
    assert sk2.solve()
    split(sk2, "c", 0, split_everywhere(sk2, "c", 0))
    assert [k.kind for k in sk2.constraints if k.kind.startswith("touch")] == ["touch_arc"] and sk2.solve()
    sk3, c3 = circle_and_line()
    sk3.constraints.append(Constraint("touch_circle", [0, 0]))
    sk3.add_line(sk3.add_point(0, -20), sk3.add_point(0, 20))
    assert sk3.solve()
    result = trim(sk3, piece_at(sk3, (-10, 0), 0.5))  # the left half goes
    assert "touch_circle" not in result.dropped and any(k.kind == "touch_arc" for k in sk3.constraints)


def test_snapping_to_where_a_line_would_touch():
    sk = Sketch(standard_plane("XY"))
    sk.add_circle(sk.add_point(0, 0), 10)
    a = math.acos(10 / 30)  # from (30, 0) the line touches at ±a
    t = (10 * math.cos(a), 10 * math.sin(a))
    snap = find_snap(sk, (t[0] + 0.2, t[1] - 0.3), 0.5, start=(None, (30, 0)))
    assert snap.kind == "touch" and snap.circle == 0 and snap.uv == pytest.approx(t)
    assert snap.describe(sk) == "tangent to the circle"
    assert find_snap(sk, (t[0] + 0.2, t[1] - 0.3), 0.5).kind == "on_circle"  # no line being drawn
    assert find_snap(sk, (3, 9.4), 0.5, start=(None, (0, 5))).kind == "on_circle"  # starting inside it
    arc = Sketch(standard_plane("XY"))
    arc.add_arc(arc.add_point(0, 0), arc.add_point(10, 0), arc.add_point(-10, 0))  # the top half only
    assert find_snap(arc, (t[0], -t[1]), 0.5, start=(None, (30, 0))).kind != "touch"
    assert find_snap(arc, t, 0.5, start=(None, (30, 0))).kind == "touch"


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.new_sketch()
    return win


def test_drawing_a_line_to_touch_and_the_button(w):
    sk = w.sketch
    c = sk.add_point(0, 0)
    sk.add_circle(c, 10)
    w.set_tool("line")
    a = math.acos(10 / 30)
    t = (10 * math.cos(a), 10 * math.sin(a))
    w._push_sketch_undo()
    w.sketcher._draw_at(None, (30, 0), find_snap(sk, (30, 0), 0.5))
    snap = find_snap(sk, t, 0.5, start=w.pending)
    w.sketcher._draw_at(None, snap.uv, snap)
    assert any(k.kind == "touch_circle" for k in sk.constraints)
    sk.circles[0] = (c, 10.0)
    sk.constraints.append(Constraint("diameter", [0], 16.0))
    assert sk.solve() and _gap(sk, 0, c, 8) < 1e-6  # still touching as it shrinks
    w.cancel()
    w.set_tool("select")
    sk.add_line(sk.add_point(-20, 20), sk.add_point(20, 25))
    w.view.sketch_sel = {("l", 1), ("c", 0)}
    assert w.constraint_editor.quick_kinds([], [1], [0]) == ["tangent"]
    w.add_constraint("tangent")
    assert sk.constraints[-1] == Constraint("touch_circle", [1, 0]) and _gap(sk, 1, c, 8) < 1e-6
