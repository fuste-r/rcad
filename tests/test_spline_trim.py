"""Trimming with splines: a spline trimmed between the curves that cross it stays a spline that
follows the old curve; a spline cuts the lines, arcs and circles it crosses; points snap onto it."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, nearest_on_edge, standard_plane
from rcad.snapping import find_snap
from rcad.trim import cuts, piece_at, trim

from test_trim import _do, _xy


def arch():
    """A spline from (0, 0) up through (10, 10) to (20, 0) (y = 10 - (x - 10)² / 10), crossed by a
    vertical line at x = 10 from y = -5 to 20 (line 0) and a horizontal one at y = 5 (line 1)."""
    sk = Sketch(standard_plane("XY"))
    sk.add_spline([sk.add_point(*q) for q in [(0, 0), (10, 10), (20, 0)]])
    sk.add_line(sk.add_point(10, -5), sk.add_point(10, 20))
    sk.add_line(sk.add_point(-5, 5), sk.add_point(25, 5))
    assert sk.solve()
    return sk


def on_parabola(sk, i):
    return max(abs(v - (10 - (u - 10) ** 2 / 10)) for u, v in sk.spline_polyline(i, 200))


def test_where_a_spline_is_crossed():
    sk = arch()
    at = sorted(tuple(np.round(c.uv, 6)) for c in cuts(sk, "s", 0))
    x = 10 - math.sqrt(50)  # where y = 5
    assert at == [(round(x, 6), 5), (10, 10), (round(20 - x, 6), 5)]
    assert sorted(tuple(np.round(c.uv, 6)) for c in cuts(sk, "l", 0)) == [(10, 5), (10, 10)]
    assert [c.cutter for c in cuts(sk, "l", 1) if c.cutter[0] == "s"] == [("s", 0), ("s", 0)]


def test_trim_the_middle_of_a_spline():
    sk = arch()
    piece = piece_at(sk, (12, 9.6), 0.5)  # shown from the top to the right crossing, along the curve
    right = (20 - (10 - math.sqrt(50)), 5)
    assert piece.polyline[0] == pytest.approx((10, 10)) and piece.polyline[-1] == pytest.approx(right)
    assert max(abs(v - (10 - (u - 10) ** 2 / 10)) for u, v in piece.polyline) < 1e-6
    assert all(10 - 1e-9 <= u <= right[0] + 1e-9 for u, _ in piece.polyline)
    _do(sk, (12, 9.6))  # between the top and the right crossing
    assert len(sk.splines) == 2 and all(on_parabola(sk, i) < 2e-3 for i in range(2))
    ends = sorted(tuple(np.round(sk.points[p], 6)) for sp in sk.splines for p in (sp[0], sp[-1]))
    assert ends == sorted([(0, 0), (10, 10), (round(20 - (10 - math.sqrt(50)), 6), 5), (20, 0)])
    left = next(sp for sp in sk.splines if sk.points[sp[0]] == pytest.approx([0, 0]))
    assert sk.points[left[-1]] == pytest.approx([10, 10])  # its old point there, where the line crosses
    _do(sk, (19, 1.9))  # the stub left on the right: nothing crosses it now, so all of it goes
    assert len(sk.splines) == 1 and [tuple(np.round(sk.points[p], 6)) for p in (left[0], left[-1])] == [(0, 0), (10, 10)]


def test_a_spline_cuts_a_line_and_a_closed_spline_trims_to_an_open_one():
    sk = arch()
    _do(sk, (10, 15))  # the vertical line above the arch: cut back to it
    a, b = sk.lines[0]
    assert sorted([sk.points[a][1], sk.points[b][1]]) == pytest.approx([-5, 10])
    loop = Sketch(standard_plane("XY"))
    pts = [loop.add_point(*q) for q in [(0, 0), (10, -5), (20, 0), (10, 5)]]
    loop.add_spline(pts + [pts[0]])
    loop.add_line(loop.add_point(10, -10), loop.add_point(10, 10))
    assert loop.solve()
    _do(loop, (20, 0))  # the right half, between where the line crosses
    assert len(loop.splines) == 1 and not loop.spline_closed(0)
    us = [u for u, _ in loop.spline_polyline(0, 50)]
    assert max(us) == pytest.approx(10, abs=1e-6) and min(us) < 1
    alone = Sketch(standard_plane("XY"))
    alone.add_spline([alone.add_point(*q) for q in [(0, 0), (5, 5), (10, 0)]])
    _do(alone, (5, 5))  # nothing crosses it: it goes
    assert alone.splines == [] and alone.points == []


def test_tangent_and_construction_carry_over():
    sk = Sketch(standard_plane("XY"))
    a, b = sk.add_point(-10, 0), sk.add_point(0, 0)
    sk.add_line(a, b)
    sk.add_spline([b, sk.add_point(10, 10), sk.add_point(20, 0)])
    sk.constraints.append(Constraint("tangent_spline", [0, 0]))
    sk.add_line(sk.add_point(15, -5), sk.add_point(15, 20))
    sk.set_construction([("s", 0)], True)
    assert sk.solve()
    _do(sk, (18, 3))
    assert len(sk.splines) == 1 and sk.is_construction("s", 0)
    assert any(c.kind == "tangent_spline" and c.refs == [0, 0] for c in sk.constraints)
    t = sk.spline_edge(0).tangent_at(0)
    assert (t.X, t.Y) == pytest.approx((1, 0))


def test_snapping_onto_a_spline():
    sk = arch()
    snap = find_snap(sk, (15, 7.7), 0.5)
    assert snap.kind == "on_spline" and snap.spline == 0
    assert [c.kind for c in snap.constraints(9)] == ["point_on_spline"]  # held there
    u, v = snap.uv
    assert v == pytest.approx(10 - (u - 10) ** 2 / 10, abs=1e-6)
    assert snap.describe(sk) == "on spline"
    t, q, d = nearest_on_edge(sk.spline_edge(0), (10, 20))
    assert q == pytest.approx((10, 10)) and d == pytest.approx(10) and t == pytest.approx(0.5, abs=0.01)


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_trim_tool_on_a_spline(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.view.resize(1000, 700)
    w.new_sketch()
    w.view.camera.dist = 150
    s = arch()
    sk = w.sketch
    sk.points, sk.lines, sk.splines = s.points, s.lines, s.splines
    sk.solve()
    w.set_tool("trim")
    w.on_hover(*_xy(w, (12, 9.6)))
    assert len(w.view.trim_preview) == 1 and len(w.view.trim_preview[0]) > 10  # the curved piece
    w.on_click(*_xy(w, (12, 9.6)), Qt.LeftButton, Qt.NoModifier)
    assert len(w.sketch.splines) == 2 and w.statusBar().currentMessage() == "Trimmed 1 piece."
    w.undo()
    assert w.sketch.splines == [(0, 1, 2)]
