"""Trimming, splitting and offsetting ellipses: what is left (or each piece, or the offset) is a
spline that follows the ellipse closely; an ellipse also cuts the curves it crosses."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.offset import offset
from rcad.sketch import Sketch, nearest_on_edge, standard_plane
from rcad.trim import cuts, piece_at, split, split_spots, trim


def crossed():
    """An ellipse 20 × 10 round the origin, with a line up through u = 10."""
    sk = Sketch(standard_plane("XY"))
    sk.add_ellipse(sk.add_point(0, 0), sk.add_point(20, 0), sk.add_point(0, 10))
    sk.add_line(sk.add_point(10, -20), sk.add_point(10, 20))
    return sk


def _off_ellipse(edge, a=20, b=10):
    return max(abs(math.hypot(*(np.array(tuple(edge @ t)[:2]) / (a, b))) - 1) for t in np.linspace(0, 1, 101))


def test_trimming_leaves_a_spline_along_the_rest():
    sk = crossed()
    hit = (10.0, 10 * math.sqrt(0.75))
    assert sorted(c.uv for c in cuts(sk, "e", 0)) == [pytest.approx((hit[0], -hit[1])), pytest.approx(hit)]
    piece = piece_at(sk, (19.9, 0.5), 0.5)
    assert piece.kind == "e" and len(piece.polyline) > 10
    res = trim(sk, piece)
    assert res.dropped == [] and sk.ellipses == [] and len(sk.splines) == 1
    edge = sk.spline_edge(0)
    assert _off_ellipse(edge) < 1e-4 and tuple(edge @ 0)[:2] == pytest.approx(hit)  # the far side, from hit round
    assert len(sk.points) == 2 + len(sk.splines[0])  # the ellipse's centre and axis ends went
    (region,) = sk.regions()  # the line closes what is left
    cap = 20 * 10 * (math.acos(0.5) - 0.5 * math.sqrt(0.75))  # the piece of the ellipse right of u = 10
    assert region.face.area == pytest.approx(math.pi * 200 - cap, rel=1e-4)
    assert sk.solve()


def test_the_ellipse_cuts_the_line_and_a_lone_ellipse_goes_whole():
    sk = crossed()
    piece = piece_at(sk, (10, 15), 0.5)  # the top of the line, above the ellipse
    assert piece.kind == "l" and piece.lo.cutter == ("e", 0)
    trim(sk, piece)
    assert sk.points[sk.lines[0][1]] == pytest.approx([10, 10 * math.sqrt(0.75)])
    lone = Sketch(standard_plane("XY"))
    lone.add_ellipse(lone.add_point(0, 0), lone.add_point(20, 0), lone.add_point(0, 10))
    trim(lone, piece_at(lone, (0, 10), 0.5))
    assert lone.ellipses == [] and lone.points == []


def test_splitting_makes_two_splines_that_still_close_it():
    sk = crossed()
    kind, i, at = split_spots(sk, (19.9, 0.5), 0.5)
    assert kind == "e" and len(at) == 2
    split(sk, kind, i, at)
    assert sk.ellipses == [] and len(sk.splines) == 2
    assert all(_off_ellipse(sk.spline_edge(j)) < 1e-4 for j in range(2))
    assert len(sk.regions()) == 2 and sk.solve()


@pytest.mark.parametrize("flip, gap", [(False, 2.0), (True, -2.0)])
def test_offset_is_a_closed_spline_at_the_distance(flip, gap):
    sk = crossed()
    res = offset(sk, [("e", 0)], 2.0, flip=flip)
    (item,) = res.items
    assert item[0] == "s" and sk.spline_closed(item[1]) and sk.ellipses == [(0, 1, 2)]
    edge, ell = sk.spline_edge(item[1]), sk.ellipse_edge(0)
    ds = [nearest_on_edge(ell, tuple(edge @ t)[:2])[2] for t in np.linspace(0, 1, 60)]
    assert ds == pytest.approx([abs(gap)] * 60, abs=0.011)
    outside = math.hypot(*(np.array(tuple(edge @ 0.1)[:2]) / (20, 10))) > 1
    assert outside is (gap > 0)


def test_offset_too_far_inside_says_so():
    from rcad.offset import OffsetError
    sk = crossed()
    with pytest.raises(OffsetError, match="ellipse bends too tightly"):
        offset(sk, [("e", 0)], 8.0, flip=True)  # its ends bend at radius 100/20 = 5


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.new_sketch()
    return win


def test_the_tools(w):
    s = crossed()
    sk = w.sketch
    sk.points, sk.lines, sk.ellipses = s.points, s.lines, s.ellipses
    sk.version += 1
    w.set_tool("trim")
    w._push_sketch_undo()  # (as a click does)
    assert w._trim_at([(-19.9, 0.5)], 0.5)
    assert sk.ellipses == [] and len(sk.splines) == 1
    w.undo()
    assert len(w.sketch.ellipses) == 1 and w.sketch.splines == []
    w.set_tool("select")
    w.view.sketch_sel = {("e", 0)}
    w.offset_selection()
    assert w.tool_bar.active
    w.tool_bar.fields["distance"].setText("3")
    w.tool_bar.finish()
    assert len(w.sketch.splines) == 1 and w.sketch.spline_closed(0)
