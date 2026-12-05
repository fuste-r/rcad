"""Angle dimensions, equal radius, and dimensions that keep a formula and follow the variables."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, line_angle, standard_plane
from rcad.typed_values import evaluate_kept, keepable, names_variable
from rcad.units import INCH, MM


def wedge():
    """Two lines from the origin; the first is fixed along +u."""
    s = Sketch(standard_plane("XY"))
    o, a, b = s.add_point(0, 0), s.add_point(30, 0), s.add_point(20, 25)
    s.add_line(o, a), s.add_line(o, b)
    s.constraints += [Constraint("fixed", [o]), Constraint("horizontal", [0]), Constraint("distance", [o, b], 30.0)]
    return s


def test_the_solver_holds_an_angle_between_two_lines():
    s = wedge()
    for deg in (30.0, 120.0, 170.0):
        s.constraints = [c for c in s.constraints if c.kind != "angle"] + [Constraint("angle", [0, 1], deg)]
        assert s.solve()
        assert line_angle(s, 0, 1) == pytest.approx(deg)
    assert math.dist(s.points[0], s.points[2]) == pytest.approx(30)


def test_equal_radius_between_circles_and_arcs():
    s = Sketch(standard_plane("XY"))
    c0 = s.add_circle(s.add_point(0, 0), 5)
    c1 = s.add_circle(s.add_point(30, 0), 8)
    m, a, b = s.add_point(60, 0), s.add_point(63, 0), s.add_point(60, 3)
    arc = s.add_arc(m, a, b)
    s.constraints += [Constraint("diameter", [c0], 10.0), Constraint("equal_radius", [c0, c1]),
                      Constraint("equal_radius_ca", [c0, arc])]
    assert s.solve()
    assert s.circles[1][1] == pytest.approx(5) and s.arc_geometry(arc)[1] == pytest.approx(5)
    s.delete("c", c1)  # the constraints on what went are dropped, the rest renumbered
    assert [c.kind for c in s.constraints] == ["diameter", "equal_radius_ca"] and s.solve()


def test_a_dimension_keeps_its_formula_in_any_display_unit():
    assert names_variable("wall*2", {"wall": 1}) and not names_variable("walls*2", {"wall": 1})
    kept = keepable("wall + 2", INCH)
    assert kept == "wall + 2in" and evaluate_kept(kept, {"wall": 10.0}) == pytest.approx(60.8)
    assert keepable("wall + 2", MM) == "wall + 2"
    assert keepable("12in + wall*2.5", INCH) == "12in + wall*2.5in"
    assert evaluate_kept("a/2", {"a": 90.0}, "angle") == pytest.approx(45)
    s = wedge()
    s.variables = {"a": 25.0}
    s.constraints.append(Constraint("angle", [0, 1], 1.0, expression="a*2"))
    assert s.solve() and s.constraints[-1].value == pytest.approx(50) and line_angle(s, 0, 1) == pytest.approx(50)
    s.constraints[-1].expression = "missing*2"
    with pytest.raises(ValueError, match="missing"):
        s.solve()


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


def test_d_on_two_lines_sets_their_angle_or_their_gap(win):
    w = win
    sk = w.sketch
    for u, v in ((0, 0), (30, 0), (0, 0), (20, 25)):
        sk.add_point(u, v)
    sk.add_line(0, 1), sk.add_line(2, 3)
    sk.solve()
    w.view.sketch_sel = {("l", 0), ("l", 1)}
    w.shortcut_dimension()
    bar = w.tool_bar
    assert bar.active and sk.constraints[-1].kind == "angle"
    assert bar.fields["value"].quantity == "angle"
    bar.fields["value"].setText("30")
    assert line_angle(sk, 0, 1) == pytest.approx(30)
    bar.finish()
    w.view._sync_dim_labels()  # (as a repaint would)
    labels = [l.text() for l in w.view._dim_labels if not l.isHidden()]
    assert "∠ 30°" in labels
    (au, av), (bu, bv) = (sk.points[i] for i in sk.lines[0])
    sk.add_point(au, av + 10), sk.add_point(bu, bv + 10)
    sk.add_line(4, 5)
    w.view.sketch_sel = {("l", 0), ("l", 2)}  # parallel: D sets the gap
    w.shortcut_dimension()
    assert w.tool_bar.active and sk.constraints[-1].kind == "spacing"
    w.tool_bar.cancel()
    w.view.sketch_sel = {("l", 0), ("l", 2)}
    w.add_constraint("angle")
    assert "parallel" in w.statusBar().currentMessage() and sk.constraints[-1].kind == "angle"


def test_equal_radius_on_several_circles_and_a_fillet(win):
    w = win
    sk = w.sketch
    for i, r in enumerate((4.0, 6.0, 9.0)):
        sk.add_circle(sk.add_point(30 * i, 0), r)
    sk.solve()
    w.view.sketch_sel = {("c", 0), ("c", 1), ("c", 2)}
    assert w.constraint_editor.quick_kinds([], [], [0, 1, 2]) == ["equal_radius"]
    w.add_constraint("equal_radius")
    assert [c.kind for c in sk.constraints] == ["equal_radius", "equal_radius"]
    radii = [r for _c, r in sk.circles]
    assert radii[1] == pytest.approx(radii[0]) and radii[2] == pytest.approx(radii[0])
    # a rounded corner's arc joins in, and the circles follow its radius
    sk.add_rect(100, 0, 140, 30)
    sk.solve()
    w.view.sketch_sel = {("p", 3 + 2)}
    w.sketch_fillet()
    w.tool_bar.finish()
    w.view.sketch_sel = {("c", 0), ("a", 0)}
    assert w.constraint_editor.quick_kinds([], [], [0], [0])[0] == "equal_radius"
    w.add_constraint("equal_radius")
    assert sk.constraints[-1].kind == "equal_radius_ca"
    dim = next(i for i, c in enumerate(sk.constraints) if c.kind == "radius")
    w.edit_dimension(dim)
    w.tool_bar.fields["value"].setText("3")
    w.tool_bar.finish()
    assert [r for _c, r in sk.circles] == pytest.approx([3, 3, 3])


def test_a_dimension_typed_with_a_variable_follows_it(win, monkeypatch):
    import rcad.app as appmod
    w = win
    w.doc.variables = {"wall": 5.0}
    sk = w.sketch
    sk.add_circle(sk.add_point(0, 0), 7)
    sk.solve()
    w.view.sketch_sel = {("c", 0)}
    w.add_constraint("diameter")
    w.tool_bar.fields["value"].setText("wall*4")
    w.tool_bar.finish()
    c = sk.constraints[-1]
    assert c.expression == "wall*4" and c.value == pytest.approx(20) and sk.circles[0][1] == pytest.approx(10)
    w.view._sync_dim_labels()
    assert any(l.text() == "Ø wall*4 = 20 mm" for l in w.view._dim_labels if not l.isHidden())
    w.edit_dimension(0)  # the bar shows the formula, not the number
    assert w.tool_bar.fields["value"].text() == "wall*4"
    w.tool_bar.finish()

    w.finish_sketch()

    class Dialog:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            return True

        def variables(self):
            return {"wall": 6.0}

    monkeypatch.setattr(appmod, "VariablesDialog", Dialog)
    w._edit_variables()
    sk = w.doc.features[0].sketch
    assert sk.constraints[0].value == pytest.approx(24) and sk.circles[0][1] == pytest.approx(12)
    copy = Sketch.from_dict(sk.to_dict())  # saved with the formula
    assert copy.constraints[0].expression == "wall*4"


def test_typing_a_plain_number_drops_the_formula(win):
    w = win
    w.doc.variables = {"wall": 5.0}
    sk = w.sketch
    sk.add_circle(sk.add_point(0, 0), 7)
    sk.constraints.append(Constraint("diameter", [0], 20.0, expression="wall*4"))
    sk.variables = w.doc.variables
    sk.solve()
    w.edit_dimension(0)
    w.tool_bar.fields["value"].setText("12")
    w.tool_bar.finish()
    assert sk.constraints[0].expression is None and sk.circles[0][1] == pytest.approx(6)


def test_lines_that_meet_are_measured_at_the_corner_you_see():
    s = Sketch(standard_plane("XY"))
    o, a, b = s.add_point(0, 0), s.add_point(50, 0), s.add_point(30, 30)
    s.add_line(o, a), s.add_line(a, b), s.add_line(b, o)  # the last line runs into the corner at o
    s.constraints += [Constraint("fixed", [o]), Constraint("horizontal", [0])]
    assert line_angle(s, 0, 2) == pytest.approx(45)
    s.constraints.append(Constraint("angle", [0, 2], 35.0))
    assert s.solve() and line_angle(s, 0, 2) == pytest.approx(35)
    u, v = s.points[b]
    assert u > 0 and v > 0 and math.degrees(math.atan2(v, u)) == pytest.approx(35)  # still the same triangle
