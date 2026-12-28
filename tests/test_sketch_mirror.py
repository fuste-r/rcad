"""The sketch's Mirror tool: click the mirror line, then what to mirror; each shows its image as it is
clicked, and Enter (or ✓, or another tool) adds them."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, reflect_point_across_line, standard_plane
from rcad.sketch_transform import linear_pattern, mirror

from test_shortcuts import press


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.new_sketch()
    win.view.camera.dist = 150
    sk = win.sketch
    sk.add_line(sk.add_point(0, -20), sk.add_point(0, 20))  # line 0: the mirror line
    sk.add_line(sk.add_point(0, 10), sk.add_point(15, 10))  # 1-3: half an outline, its ends on the line
    sk.add_line(3, sk.add_point(15, -10))
    sk.add_line(4, sk.add_point(0, -10))
    sk.add_circle(sk.add_point(25, 0), 4)
    assert sk.solve()
    return win


def click(w, u, v):
    x, y = w.view.camera.project(np.array([(u, v, 0)], float), 1000, 700)[0][:2]
    w.on_hover(x, y)
    w.on_click(x, y, Qt.LeftButton, Qt.NoModifier)
    w.on_hover(x, y)  # (moving on must not wipe what is shown)


def undo_steps(w):
    return len(w._sketch_undo.get(w.sketch_index, []))


def test_each_click_shows_its_mirror_image_and_enter_adds_them(w):
    sk, steps = w.sketch, undo_steps(w)
    w.tool_actions["mirror"].trigger()
    assert w.tool == "mirror" and "line to mirror across" in w.statusBar().currentMessage()
    click(w, 0, 15)
    assert w.mirror_tool.axis == 0 and w.view.preview == [] and w.view.tool_sel == {("l", 0)}
    click(w, 7, 10)
    assert len(w.view.preview) == 1
    assert w.view.preview[0][:, :2].tolist() == [pytest.approx([0, 10]), pytest.approx([-15, 10])]
    assert w.quick.labels()[0] == "✓ Mirror"
    click(w, 15, 0)
    click(w, 29, 0)  # the circle
    assert len(w.view.preview) == 3 and w.view.preview[2][:, 0].max() == pytest.approx(-21)
    assert len(sk.lines) == 4 and len(sk.circles) == 1 and undo_steps(w) == steps  # nothing added yet
    press(w, Qt.Key_Return)
    assert len(sk.lines) == 6 and len(sk.circles) == 2 and undo_steps(w) == steps + 1
    assert w.tool == "select" and w.view.preview == [] and w.view.tool_sel == set()
    w.undo()
    assert len(w.sketch.lines) == 4 and len(w.sketch.circles) == 1


def test_a_second_click_and_undo_take_picks_back_and_escape_drops_them(w):
    w.set_tool("mirror")
    click(w, 25, 4)  # a circle is no mirror line
    assert not w.mirror_tool.picking
    click(w, 0, 15)
    click(w, 0, 15)  # the mirror line itself
    click(w, 60, 30)  # nothing there
    assert w.mirror_tool.items == []
    click(w, 7, 10)
    click(w, 15, 0)
    click(w, 7, 10)
    assert w.mirror_tool.items == [("l", 2)] and len(w.view.preview) == 1
    w.undo()
    assert w.mirror_tool.items == [] and w.mirror_tool.picking and len(w.sketch.lines) == 4
    click(w, 15, 0)
    press(w, Qt.Key_Delete)
    assert len(w.sketch.lines) == 4  # what is picked isn't the selection
    w.cancel()
    assert not w.mirror_tool.picking and w.view.preview == [] and w.tool == "mirror"
    w.cancel()
    assert w.tool == "select" and len(w.sketch.lines) == 4


def test_half_an_outline_closes_and_follows_the_original(w):
    sk = w.sketch
    w.set_tool("mirror")
    for at in ((0, 15), (7, 10), (15, 0), (7, -10), (29, 0)):
        click(w, *at)
    n = len(sk.points)
    w.set_tool("line")  # going on to another tool keeps the images
    assert w.tool == "line" and len(sk.lines) == 7
    assert len(sk.points) == n + 3  # two corners and the circle's centre: the ends on the line are shared
    outline = set(sk.lines[1:4] + sk.lines[4:7])
    ends = [p for ab in outline for p in ab]
    assert all(ends.count(p) == 2 for p in ends)  # one closed loop
    sk.constraints += [Constraint("diameter", [0], 10.0), Constraint("distance", [2, 3], 18.0)]
    assert sk.solve()
    assert sk.circles[1][1] == pytest.approx(5)
    twin = next(c.refs[1] for c in sk.constraints if c.kind == "symmetry" and c.refs[0] == 3)
    (u, v), (u2, v2) = sk.points[3], sk.points[twin]
    assert (u2, v2) == pytest.approx((-u, v), abs=1e-6)
    assert sk.points[2][0] == pytest.approx(0, abs=1e-6)  # still on the mirror line


def test_mirroring_twice_across_a_line_and_leaving_the_sketch(w):
    sk = w.sketch
    for at in ((7, 10), (15, 0)):
        w.set_tool("mirror")
        click(w, 0, 15)
        click(w, *at)
        w.mirror_tool.accept()
    assert len(sk.lines) == 6 and sk.solve()
    assert sum(c.kind == "fixed" for c in sk.constraints) == 2  # the line's ends, once each
    w.set_tool("mirror")
    click(w, 0, 15)
    click(w, 29, 0)
    w.finish_sketch()
    assert w.mode == "model" and len(sk.circles) == 2 and not w.mirror_tool.picking


@pytest.mark.parametrize("held", [
    [Constraint("vertical", [0])], [Constraint("distance", [0, 1], 40.0)],
    [Constraint("fixed", [0]), Constraint("vertical", [0]), Constraint("distance", [0, 1], 40.0)]])
def test_the_button_mirrors_across_a_line_that_is_constrained(w, held):
    """A drawn mirror line is mostly vertical or horizontal already: fixing both its ends repeats that."""
    sk = w.sketch
    sk.constraints += held + [Constraint("horizontal", [1]), Constraint("vertical", [2])]
    assert sk.solve()
    w.set_tool("mirror")
    for at in ((0, 15), (7, 10), (15, 0)):
        click(w, *at)
    QTest.mouseClick(w.quick.buttons[0], Qt.LeftButton)
    assert len(sk.lines) == 6 and sk.solve() and w.tool == "select"
    assert sk.points[0] == pytest.approx([0, -20]) and sk.points[1] == pytest.approx([0, 20])


def test_a_mirror_the_sketch_cannot_take_keeps_what_was_picked(w, monkeypatch):
    sk = w.sketch
    w.mirror_tool.start(0)
    w.mirror_tool.pick(("l", 1))
    solve = Sketch.solve
    monkeypatch.setattr(Sketch, "solve", lambda s, *a: len(s.lines) == 4 and solve(s, *a))
    press(w, Qt.Key_Return)
    assert len(sk.lines) == 4 and w.mirror_tool.items == [("l", 1)] and len(w.view.preview) == 1
    assert "Can't mirror" in w.statusBar().currentMessage()


def test_symmetry_holds_two_points_or_starts_the_tool(w):
    sk = w.sketch
    a, b = sk.add_point(10, 30), sk.add_point(-8, 29)
    w.view.sketch_sel = {("p", a), ("p", b), ("l", 0)}
    w.add_constraint("symmetry")
    image = reflect_point_across_line(sk.points[a], sk.points[0], sk.points[1])  # (the line may move too)
    assert w.tool == "select" and sk.points[b] == pytest.approx(image, abs=1e-6)
    w.view.sketch_sel = {("l", 0)}
    w.add_constraint("symmetry")
    assert w.tool == "mirror" and w.mirror_tool.axis == 0


def test_copied_arcs_solve_and_follow():
    """An arc ending on the mirror line shares that end; a pattern's arcs are copies the same way."""
    sk = Sketch(standard_plane("XY"))
    axis = sk.add_line(sk.add_point(0, -20), sk.add_point(0, 20))
    sk.add_arc(sk.add_point(10, 0), sk.add_point(0, 0), sk.add_point(10, -10))
    assert sk.solve()
    sk.constraints += mirror(sk, [("a", 0)], axis)
    assert sk.solve() and sk.arcs[1][2] == sk.arcs[0][1]
    sk.constraints.append(Constraint("radius", [0], 8.0))
    assert sk.solve() and sk.arc_geometry(1)[1] == pytest.approx(8)
    sk.constraints.append(Constraint("radius", [1], 5.0))
    assert not sk.solve()  # a contradiction is still refused

    sk = Sketch(standard_plane("XY"))
    sk.add_arc(sk.add_point(10, 0), sk.add_point(15, 0), sk.add_point(10, 5))
    linear_pattern(sk, [("a", 0)], 3, 30.0)
    assert sk.solve() and sk.dof == 5
    (u, v), (u2, v2) = sk.arc_geometry(0)[0], sk.arc_geometry(2)[0]
    assert (u2 - u, v2 - v) == pytest.approx((60, 0), abs=1e-6)
