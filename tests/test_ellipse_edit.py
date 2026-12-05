"""Trimming, splitting and offsetting ellipses: what is left (or each piece) is an elliptical arc on
the same ellipse, the offset a spline that follows it closely; an ellipse also cuts the curves it
crosses, and a point can be held on an ellipse."""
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


def test_trimming_leaves_an_elliptical_arc():
    sk = crossed()
    hit = (10.0, 10 * math.sqrt(0.75))
    assert sorted(c.uv for c in cuts(sk, "e", 0)) == [pytest.approx((hit[0], -hit[1])), pytest.approx(hit)]
    piece = piece_at(sk, (19.9, 0.5), 0.5)
    assert piece.kind == "e" and len(piece.polyline) > 10
    res = trim(sk, piece)
    assert res.dropped == [] and sk.splines == [] and len(sk.ellipses) == 1
    assert sk.ellipses[0][:3] == (0, 1, 2) and sk.ellipse_span(0) is not None
    edge = sk.ellipse_edge(0)
    assert _off_ellipse(edge) < 1e-9 and tuple(edge @ 0)[:2] == pytest.approx(hit)  # the far side, from hit round
    assert tuple(edge @ 1)[:2] == pytest.approx((hit[0], -hit[1]))
    assert [c.kind for c in res.keep] == ["point_on_line", "point_on_line"]  # its ends stay on the line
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


def test_splitting_makes_two_arcs_that_still_close_it():
    sk = crossed()
    kind, i, at = split_spots(sk, (19.9, 0.5), 0.5)
    assert kind == "e" and len(at) == 2
    split(sk, kind, i, at)
    assert sk.splines == [] and len(sk.ellipses) == 2 and {e[:3] for e in sk.ellipses} == {(0, 1, 2)}
    assert all(_off_ellipse(sk.ellipse_edge(j)) < 1e-9 for j in range(2))
    total = sum(sk.ellipse_edge(j).length for j in range(2))
    assert total == pytest.approx(math.pi * (90 - math.sqrt(70 * 50)), rel=1e-3)  # (Ramanujan's perimeter)
    assert len(sk.regions()) == 2 and sk.solve()
    assert sk.dof == 11  # centre 2, axis ends 2 + 1, the line 4, each cut point 2 less its hold on the ellipse


def test_trimming_an_arc_and_its_middle():
    sk = crossed()
    trim(sk, piece_at(sk, (19.9, 0.5), 0.5))  # an arc round the far side
    sk.add_line(sk.add_point(-10, -20), sk.add_point(-10, 20))  # cut it twice more
    piece = piece_at(sk, (-19.9, 0.5), 0.5)  # the middle of the arc goes: two arcs are left
    assert piece.kind == "e" and piece.lo is not None and piece.hi is not None
    trim(sk, piece)
    assert len(sk.ellipses) == 2 and all(sk.ellipse_span(j) for j in range(2))
    lengths = sorted(round(sk.ellipse_edge(j).length, 6) for j in range(2))
    assert lengths[0] == pytest.approx(lengths[1])  # (the same either side)
    top = piece_at(sk, (0, 9.99), 0.5)  # the top arc, between the two lines: it goes whole
    assert top.lo is None and top.hi is None
    trim(sk, top)
    assert len(sk.ellipses) == 1 and sk.solve()


def test_a_point_held_on_an_ellipse():
    from rcad.sketch import Constraint
    sk = crossed()
    p = sk.add_point(3, 15)
    sk.constraints.append(Constraint("point_on_ellipse", [p, 0]))
    sk.constraints.append(Constraint("fixed", [0]))
    assert sk.solve()
    u, v = sk.points[p]
    a = math.dist(sk.points[0], sk.points[1])
    b = math.dist(sk.points[0], sk.points[2])
    assert (u / a) ** 2 + (v / b) ** 2 == pytest.approx(1, abs=1e-6)
    sk.points[1] = [30, 0]  # a longer ellipse: the point follows it
    sk.constraints.append(Constraint("fixed", [1]))
    assert sk.solve()
    u, v = sk.points[p]
    assert (u / 30) ** 2 + (v / math.dist(sk.points[0], sk.points[2])) ** 2 == pytest.approx(1, abs=1e-6)
    sk.constraints.append(Constraint("point_on_ellipse", [1, 0]))  # an axis end is on it already
    with pytest.raises(ValueError, match="on it already"):
        sk.solve()


def test_arcs_survive_save_and_load():
    sk = crossed()
    split(sk, *split_spots(sk, (19.9, 0.5), 0.5))
    again = Sketch.from_dict(sk.to_dict())
    assert again.ellipses == sk.ellipses and len(again.regions()) == 2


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
    assert w.sketcher._trim_at([(-19.9, 0.5)], 0.5)
    assert len(sk.ellipses) == 1 and sk.ellipse_span(0) is not None and sk.splines == []
    w.undo()
    assert len(w.sketch.ellipses) == 1 and w.sketch.ellipse_span(0) is None
    w.set_tool("select")
    w.view.sketch_sel = {("e", 0)}
    w.offset_selection()
    assert w.tool_bar.active
    w.tool_bar.fields["distance"].setText("3")
    w.tool_bar.finish()
    assert len(w.sketch.splines) == 1 and w.sketch.spline_closed(0)


def test_snapping_onto_an_ellipse_holds_the_point_there():
    from rcad.snapping import find_snap
    sk = crossed()
    snap = find_snap(sk, (6, 9.7), 0.5)
    assert snap.kind == "on_ellipse" and snap.ellipse == 0
    p = sk.add_point(*snap.uv)
    (c,) = snap.constraints(p)
    assert c.kind == "point_on_ellipse" and c.refs == [p, 0]


def test_an_arc_exports_to_dxf_as_a_partial_ellipse(tmp_path):
    import ezdxf
    from rcad.dxf import write
    sk = crossed()
    trim(sk, piece_at(sk, (19.9, 0.5), 0.5))
    write(sk, str(tmp_path / "a.dxf"))
    (e,) = ezdxf.readfile(str(tmp_path / "a.dxf")).modelspace().query("ELLIPSE")
    assert e.dxf.start_param == pytest.approx(math.pi / 3) and e.dxf.end_param == pytest.approx(5 * math.pi / 3)


def test_offset_of_an_arc_is_an_open_spline_outside():
    sk = crossed()
    trim(sk, piece_at(sk, (19.9, 0.5), 0.5))
    (item,) = offset(sk, [("e", 0)], 2.0).items
    assert item[0] == "s" and not sk.spline_closed(item[1])
    edge, ell = sk.spline_edge(item[1]), sk.ellipse_edge(0, whole=True)
    ds = [nearest_on_edge(ell, tuple(edge @ t)[:2])[2] for t in np.linspace(0, 1, 30)]
    assert ds == pytest.approx([2.0] * 30, abs=0.011)
    assert math.hypot(*(np.array(tuple(edge @ 0.5)[:2]) / (20, 10))) > 1  # outside


def test_mirroring_an_arc_keeps_its_side(w):
    sk = w.sketch
    s = crossed()
    sk.points, sk.lines, sk.ellipses = s.points, s.lines, s.ellipses
    trim(sk, piece_at(sk, (19.9, 0.5), 0.5))  # the arc round the left, ends on u = 10
    axis = sk.add_line(sk.add_point(30, -5), sk.add_point(30, 5))
    sk.version += 1
    w.view.sketch_sel = {("l", axis)}
    w.add_constraint("symmetry")  # the axis first, then what goes across it
    w.view.sketch_sel = {("e", 0)}
    w.add_constraint("symmetry")
    assert len(sk.ellipses) == 2
    poly = sk.ellipse_polyline(1, 9)
    assert min(u for u, _ in poly) == pytest.approx(50, abs=1e-6)  # its ends at u = 50, round the right
    assert max(u for u, _ in poly) == pytest.approx(80, abs=1e-6)


def test_the_point_on_ellipse_constraint_from_the_selection(w):
    sk = w.sketch
    s = crossed()
    sk.points, sk.lines, sk.ellipses = s.points, s.lines, s.ellipses
    p = sk.add_point(3, 14)
    sk.version += 1
    assert w.constraint_editor.quick_kinds([p], [], [], [], [], [0]) == ["point_on_ellipse"]
    assert w.constraint_editor.quick_kinds([1], [], [], [], [], [0]) == []  # an axis end is on it already
    w.view.sketch_sel = {("p", p), ("e", 0)}
    w.add_constraint("point_on_ellipse")
    assert sk.constraints[-1].kind == "point_on_ellipse"
    u, v = sk.points[p]
    a, b = (math.dist(sk.points[0], sk.points[k]) for k in (1, 2))
    assert (u / a) ** 2 + (v / b) ** 2 == pytest.approx(1, abs=1e-6)
