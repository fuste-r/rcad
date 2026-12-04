"""Offsetting and mirroring splines: an offset spline follows the original at the distance (outward
for a loop, to either side for an open one); a mirrored spline is the mirror image, held symmetric."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.offset import OffsetError, offset
from rcad.sketch import Constraint, Sketch, nearest_on_edge, standard_plane


def arch():
    sk = Sketch(standard_plane("XY"))
    sk.add_spline([sk.add_point(*q) for q in [(0, 0), (10, 10), (20, 0)]])  # y = 10 - (x - 10)² / 10
    return sk


def _distances(sk, new, old_edge):
    return [nearest_on_edge(old_edge, q)[2] for q in sk.spline_polyline(new, 60)[3:-3]]


def test_an_open_spline_offsets_to_either_side():
    sk = arch()
    old = sk.spline_edge(0)
    res = offset(sk, [("s", 0)], 2.0)
    (_, j), = res.items
    assert len(sk.splines[j]) < 20  # a few points, not dozens
    assert res.keep == [] and all(d == pytest.approx(2, abs=0.012) for d in _distances(sk, j, old))
    top = max(v for _, v in sk.spline_polyline(j, 101))
    assert top == pytest.approx(12, abs=0.012)  # left of left-to-right travel: above the arch
    res = offset(sk, [("s", 0)], 2.0, flip=True)
    below = max(v for _, v in sk.spline_polyline(res.items[0][1], 101))
    assert below == pytest.approx(8, abs=0.012)
    with pytest.raises(OffsetError, match="bends too tightly"):
        offset(sk, [("s", 0)], 9.0, flip=True)  # its bend is 5 mm in radius at the top


def test_a_loop_offsets_outward_or_inward():
    sk = Sketch(standard_plane("XY"))
    pts = [sk.add_point(*q) for q in [(10, 0), (0, 10), (-10, 0), (0, -10)]]
    sk.add_spline(pts + [pts[0]])
    area = sk.regions()[0].face.area
    (_, out), = offset(sk, [("s", 0)], 1.0).items
    (_, inn), = offset(sk, [("s", 0)], 1.0, flip=True).items
    assert sk.spline_closed(out) and sk.spline_closed(inn)
    def shoelace(i):
        q = sk.spline_polyline(i, 400)
        return abs(sum(q[k][0] * q[k + 1][1] - q[k + 1][0] * q[k][1] for k in range(len(q) - 1))) / 2
    assert shoelace(out) > area + 50 and shoelace(inn) < area - 50
    old = sk.spline_edge(0)
    assert all(d == pytest.approx(1, abs=0.012) for i in (out, inn) for d in _distances(sk, i, old))
    assert len(sk.regions()) == 3 and sk.solve()


def test_offset_in_the_tool_keeps_construction(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.new_sketch()
    s = arch()
    w.sketch.points, w.sketch.splines = s.points, s.splines
    w.sketch.set_construction([("s", 0)], True)
    w.view.sketch_sel = {("s", 0)}
    w.set_tool("select")
    w.view.sketch_sel = {("s", 0)}
    _, _, _, more, _ = w._quick_spec()
    assert "⧉ Offset" in [m[0] for m in more]
    w.offset_selection()
    w.tool_bar.finish()
    assert len(w.sketch.splines) == 2 and w.sketch.is_construction("s", 1)


def test_mirror_a_spline(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.new_sketch()
    sk = w.sketch
    axis = sk.add_line(sk.add_point(-5, -20), sk.add_point(-5, 20))
    a, b = sk.add_point(0, 0), sk.add_point(10, 0)
    lead = sk.add_line(a, b)
    sk.add_spline([b, sk.add_point(20, 10), sk.add_point(30, 0)])
    sk.constraints.append(Constraint("tangent_spline", [lead, 0]))
    assert sk.solve()
    w.view.sketch_sel = {("l", axis)}
    w.add_constraint("symmetry")
    w.view.sketch_sel = {("l", lead), ("s", 0)}
    w.add_constraint("symmetry")
    assert len(sk.splines) == 2 and sk.solve()
    for (u, v), (u2, v2) in zip(sk.spline_polyline(0, 30), sk.spline_polyline(1, 30)):
        assert (u2, v2) == pytest.approx((-10 - u, v), abs=1e-6)  # across x = -5
    assert [c.refs[1] for c in sk.constraints if c.kind == "tangent_spline"] == [0, 1]
    sk.points[4] = [20.0, 15.0]  # move a point of the original: the copy follows
    sk.version += 1
    assert sk.solve()
    twin = next(c.refs[1] for c in sk.constraints if c.kind == "symmetry" and c.refs[0] == 4)
    (u, v), (u2, v2) = sk.points[4], sk.points[twin]
    assert v > 11 and (u2, v2) == pytest.approx((-10 - u, v), abs=1e-6)  # the copy followed
