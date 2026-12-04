"""Freehand strokes cleaned up: straight stretches become lines (level or upright ones held so),
round ones arcs, the rest splines; split at sharp corners; closed round strokes become circles or
ellipses; and the tool that draws them by dragging."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.freehand import add, clean
from rcad.sketch import Sketch, standard_plane

TOL = 0.5


def shaky(pts, amount=0.05, seed=1):
    rng = np.random.default_rng(seed)
    return [(x + rng.normal(0, amount), y + rng.normal(0, amount)) for x, y in pts]


def seg(a, b, n=40):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


def drawn(stroke):
    sk = Sketch(standard_plane("XY"))
    res = add(sk, clean(stroke, TOL))
    sk.constraints += res.keep
    assert sk.solve()
    return sk, res


def test_a_nearly_level_line_is_made_level():
    sk, res = drawn(shaky(seg((0, 0), (30, 1.2))))
    assert res.items == [("l", 0)] and [c.kind for c in sk.constraints] == ["horizontal"]
    a, b = sk.lines[0]
    assert sk.points[a][1] == pytest.approx(sk.points[b][1]) and math.dist(sk.points[a], sk.points[b]) > 29


def test_corners_split_it_and_the_pieces_share_their_ends():
    sk, res = drawn(shaky(seg((0, 0), (30, 0)) + seg((30, 0), (30, 20))[1:] + seg((30, 20), (5, 35))[1:]))
    assert res.describe() == "3 lines" and len(sk.points) == 4  # joined at the corners
    assert sorted(c.kind for c in sk.constraints) == ["horizontal", "vertical"]
    assert sk.points[sk.lines[1][0]] == pytest.approx([30, 0], abs=0.6)


def test_a_closed_outline_makes_a_region():
    square = seg((0, 0), (20, 0)) + seg((20, 0), (20, 20))[1:] + seg((20, 20), (0, 20))[1:] + seg((0, 20), (0, -0.6))[1:]
    sk, res = drawn(shaky(square))  # (it overshoots the start a little)
    assert res.describe() == "4 lines" and len(sk.points) == 4
    (region,) = sk.regions()
    assert region.face.area == pytest.approx(400, rel=0.05)


def test_round_strokes_become_arcs_circles_and_ellipses():
    for way in (1, -1):
        sk, res = drawn(shaky([(10 * math.cos(t), 10 * math.sin(way * t)) for t in np.linspace(0, 2, 80)]))
        assert res.items == [("a", 0)]
        (cu, cv), r, a0, sweep = sk.arc_geometry(0)
        assert (cu, cv, r, sweep) == pytest.approx((0, 0, 10, 2), abs=0.2)
    sk, res = drawn(shaky([(10 + 8 * math.cos(t), 5 + 8 * math.sin(t)) for t in np.linspace(0, 6.1, 120)], 0.2))
    assert res.items == [("c", 0)]
    c, r = sk.circles[0]
    assert (*sk.points[c], r) == pytest.approx((10, 5, 8), abs=0.3)
    sk, res = drawn(shaky([(20 * math.cos(t), 8 * math.sin(t)) for t in np.linspace(0, 6.15, 160)], 0.1))
    assert res.items == [("e", 0)]
    _, ra, rb, _ = sk.ellipse_geometry(0)
    assert (ra, rb) == pytest.approx((20, 8), abs=0.6)


def test_wavy_strokes_become_splines_and_a_d_mixes_a_line_and_an_arc():
    sk, res = drawn(shaky([(x, 5 * math.sin(x / 4)) for x in np.linspace(0, 40, 150)]))
    assert res.items == [("s", 0)] and not sk.spline_closed(0)
    d = seg((0, -10), (0, 10)) + [(10 * math.sin(t), 10 * math.cos(t)) for t in np.linspace(0, math.pi, 60)][1:] \
        + seg((0, -10), (0, -9.7))[1:]
    sk, res = drawn(shaky(d))
    assert sorted(res.items) == [("a", 0), ("l", 0)] and len(sk.regions()) == 1
    assert sk.regions()[0].face.area == pytest.approx(math.pi * 50, rel=0.05)
    blob = [((10 + 3 * math.sin(3 * t)) * math.cos(t), (10 + 3 * math.sin(3 * t)) * math.sin(t))
            for t in np.linspace(0, 6.22, 200)]
    sk, res = drawn(shaky(blob))
    assert res.items == [("s", 0)] and sk.spline_closed(0) and len(sk.regions()) == 1


def test_too_short_draws_nothing():
    assert clean([(0, 0), (0.5, 0.2), (1, 0)], TOL).pieces == []


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.new_sketch()
    return win


def test_the_tool_draws_by_dragging(w):
    w.set_tool("freehand")
    assert "✎ Freehand" in [a.text() for a in w.tool_actions.values()]
    cx, cy = 500, 350
    pts = [(cx + 120 * math.cos(t), cy + 120 * math.sin(t)) for t in np.linspace(0, 6.2, 90)]
    w.on_sketch_mouse("press", *pts[0])
    for p in pts[1:]:
        w.on_sketch_mouse("move", *p)
    assert len(w.view.preview) == 1 and len(w.view.preview[0]) == len(pts)
    w.on_sketch_mouse("release", *pts[-1])
    assert w.sketch.circles and w.view.preview == [] and w.view.sketch_sel == {("c", 0)}
    assert w.statusBar().currentMessage() == "Freehand: 1 circle."
    w.undo()
    assert w.sketch.circles == []
    w.on_click(cx, cy, Qt.LeftButton, Qt.NoModifier)  # a click alone draws nothing
    assert w.sketch.points == [] and "drag to draw" in w.statusBar().currentMessage()
