"""Sketch ellipses: a centre and two axis ends kept square by the solver; regions, dimensions on the
points, drawing with the tool, mirroring, patterns, deleting, files and DXF."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Constraint, Sketch, standard_plane
from rcad.sketch_measure import measure


def ellipse(ra=20, rb=10, ang=0.0):
    sk = Sketch(standard_plane("XY"))
    c = sk.add_point(0, 0)
    a = sk.add_point(ra * math.cos(ang), ra * math.sin(ang))
    b = sk.add_point(-rb * math.sin(ang), rb * math.cos(ang))
    sk.add_ellipse(c, a, b)
    return sk


def test_a_region_of_the_right_area_and_square_axes():
    sk = ellipse(20, 10, 0.3)
    assert sk.solve() and sk.status == "5 DOF"  # centre, turn, two radii
    (region,) = sk.regions()
    assert region.face.area == pytest.approx(math.pi * 20 * 10, rel=1e-6)
    sk.points[2] = [3.0, 12.0]  # dragged off square: the solver squares it again
    sk.version += 1
    assert sk.solve()
    (cu, cv), (au, av), (bu, bv) = sk.points
    assert (au - cu) * (bu - cu) + (av - cv) * (bv - cv) == pytest.approx(0, abs=1e-9)


def test_dimensions_on_its_points_fix_it():
    sk = ellipse()
    sk.constraints += [Constraint("fixed", [0]), Constraint("distance", [0, 1], 30.0),
                       Constraint("distance", [0, 2], 12.0), Constraint("phorizontal", [0, 1])]
    assert sk.solve() and sk.status == "fully constrained"
    _, ra, rb, ang = sk.ellipse_geometry(0)
    assert (ra, rb, ang) == pytest.approx((30, 12, 0))
    radii, round_ = measure(sk, {("e", 0)})
    assert radii == "Radii 30 mm × 12 mm" and round_.startswith("Round 1")  # about 135.5 round


def test_minor_longer_than_major_and_a_file_round_trip():
    sk = ellipse(5, 15)
    assert sk.ellipse_edge(0) is not None and len(sk.regions()) == 1
    again = Sketch.from_dict(sk.to_dict())
    assert again.ellipses == [(0, 1, 2)] and again.regions()[0].face.area == pytest.approx(math.pi * 75, rel=1e-6)
    assert "ellipses" not in Sketch(standard_plane("XY")).to_dict()
    sk.delete("p", 2)  # an axis end goes: so does the ellipse
    assert sk.ellipses == [] and sk.regions() == []


def test_dxf(tmp_path):
    import ezdxf
    from rcad.dxf import write
    sk = ellipse(20, 10, math.radians(30))
    path = str(tmp_path / "e.dxf")
    counts = write(sk, path)
    assert counts["ellipses"] == 1
    (e,) = ezdxf.readfile(path).modelspace().query("ELLIPSE")
    assert e.dxf.ratio == pytest.approx(0.5) and tuple(e.dxf.major_axis)[:2] == pytest.approx(
        (20 * math.cos(math.radians(30)), 20 * math.sin(math.radians(30))))


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.new_sketch()
    return win


def test_drawing_one(w):
    sk = w.sketch
    w.set_tool("ellipse")
    assert "⬭ Ellipse" in [a.text() for a in w.tool_actions.values()]
    w.sketcher._draw_at(None, (10.0, 5.0))
    w.sketcher._draw_at(None, (40.0, 5.0))  # one axis: 30 long, along U
    w.sketcher._draw_at(None, (25.0, 17.0))  # 12 out from that axis
    assert sk.ellipses and w.tool == "select" and w.view.sketch_sel == {("e", 0)}
    (cu, cv), ra, rb, ang = sk.ellipse_geometry(0)
    assert (cu, cv, ra, rb, ang) == pytest.approx((10, 5, 30, 12, 0), abs=1e-6)
    assert w._selection_text() == "Ellipse"


def test_mirror_pattern_and_delete(w):
    sk = w.sketch
    axis = sk.add_line(sk.add_point(-5, -20), sk.add_point(-5, 20))
    e = ellipse(8, 4)
    for p in e.points:
        sk.add_point(*[p[0] + 10, p[1]])
    sk.add_ellipse(2, 3, 4)
    assert sk.solve()
    w.view.sketch_sel = {("l", axis)}
    w.add_constraint("symmetry")
    w.view.sketch_sel = {("e", 0)}
    w.add_constraint("symmetry")
    assert len(sk.ellipses) == 2 and sk.solve()
    (cu, cv), ra, rb, _ = sk.ellipse_geometry(1)
    assert (cu, cv, ra, rb) == pytest.approx((-20, 0, 8, 4), abs=1e-6)
    n = len(sk.points)
    w.view.sketch_sel = {("e", 1)}
    w.delete_selection()
    assert len(sk.ellipses) == 1 and len(sk.points) == n - 3  # its centre and axis ends went with it
    from rcad.sketch_transform import linear_pattern
    linear_pattern(sk, [("e", 0)], 2, 30.0, 90.0)  # a copy 30 up
    assert len(sk.ellipses) == 2 and sk.solve() and sk.ellipse_geometry(1)[0] == pytest.approx((10, 30))


def test_circular_pattern_copies_follow():
    from rcad.sketch_transform import circular_pattern
    sk = ellipse(8, 4)
    for p in sk.points:
        p[0] += 10
    circular_pattern(sk, [("e", 0)], 5)
    assert len(sk.ellipses) == 5 and sk.solve() and sk.status == "5 DOF"  # only the original is free
    sk.points[1] = [22.0, 0.0]  # stretch the original: every copy follows
    sk.version += 1
    assert sk.solve()
    ra, rb = sk.ellipse_geometry(0)[1:3]
    assert ra > 8.5 and all(sk.ellipse_geometry(k)[1:3] == pytest.approx((ra, rb)) for k in range(5))
