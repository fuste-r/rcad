"""DXF and SVG drawings brought into a sketch: true lines, circles and arcs, in millimetres, ends joined
so outlines become regions."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ezdxf
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import drawing_import, dxf
from rcad.sketch import Sketch, standard_plane


def sketch():
    return Sketch(standard_plane("XY"))


def degrees(d):
    return [(tuple(round(x, 6) for x in c), round(r, 6), round(math.degrees(a0), 6), round(math.degrees(a1), 6))
            for c, r, a0, a1, _ in d.arcs]


def a_dxf(tmp_path, units=4):
    doc = ezdxf.new()
    doc.units = units
    m = doc.modelspace()
    m.add_lwpolyline([(0, 0, 0, 0, 0), (40, 0, 0, 0, 0), (40, 20, 0, 0, 1), (0, 20)], format="xyseb", close=True)
    m.add_circle((20, 10), 5)
    m.add_line((-10, 0), (-10, 20), dxfattribs={"layer": "Construction"})
    m.add_arc((60, 0), 10, 0, 90, dxfattribs={"extrusion": (0, 0, -1)})  # seen from below: mirrored
    block = doc.blocks.new("TAB")
    block.add_line((0, 0), (5, 0))
    m.add_blockref("TAB", (100, 100))
    m.add_spline([(0, 60), (10, 70), (20, 60), (30, 70)])
    path = tmp_path / "plate.dxf"
    doc.saveas(path)
    return str(path)


def test_a_dxf_in_millimetres_and_inches(tmp_path):
    d = drawing_import.read(a_dxf(tmp_path))
    assert d.name == "plate.dxf" and d.approximated == 0 and len(d.splines) == 1  # the spline, through its fit points
    assert ((20.0, 10.0), 5.0, False) in d.circles
    # the bulge from (40, 20) to (0, 20): a half circle bulging up, and the mirrored arc
    assert degrees(d) == [((20, 20), 20, 0, 180), ((-60, 0), 10, 90, 180)]
    assert ((-10.0, 0.0), (-10.0, 20.0), True) in [(tuple(a), tuple(b), c) for a, b, c in d.lines]
    assert ((100.0, 100.0), (105.0, 100.0), False) in [(tuple(a), tuple(b), c) for a, b, c in d.lines]
    inch = drawing_import.read(a_dxf(tmp_path, units=1))
    assert ((20 * 25.4, 10 * 25.4), 5 * 25.4, False) == tuple(inch.circles[0][:2]) + (False,)


def test_placed_into_a_sketch_the_outline_is_a_region(tmp_path):
    d = drawing_import.read(a_dxf(tmp_path))
    sk = sketch()
    added = drawing_import.place(sk, d)
    assert sk.solve() and ("l", 0) in added and len(added) == d.count()
    plate = 40 * 20 + math.pi * 20 ** 2 / 2
    areas = sorted(round(r.face.area, 3) for r in sk.regions())
    assert areas == sorted([round(plate - math.pi * 25, 3), round(math.pi * 25, 3)])
    assert sk.construction == {("l", 3)}  # three straight sides, then the construction line
    moved = sketch()
    drawing_import.place(moved, d, 2.0, 100, 0)
    assert moved.circles[0][1] == pytest.approx(10) and moved.points[moved.circles[0][0]] == pytest.approx([140, 20])


def test_an_exported_sketch_comes_back(tmp_path):
    sk = sketch()
    sk.add_rect(0, 0, 30, 10)
    c = sk.add_point(15, 5)
    sk.add_arc(c, sk.add_point(18, 5), sk.add_point(12, 5))
    sk.add_circle(sk.add_point(50, 0), 4)
    sk.set_construction([("c", 0)], True)
    path = str(tmp_path / "s.dxf")
    dxf.write(sk, path)
    d = drawing_import.read(path)
    again = sketch()
    drawing_import.place(again, d)
    assert (len(again.lines), len(again.circles), len(again.arcs)) == (4, 1, 1)
    assert again.is_construction("c", 0) and again.arc_geometry(0)[1] == pytest.approx(3)


SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" viewBox="0 0 100 50">
 <rect x="10" y="10" width="40" height="20"/>
 <circle cx="70" cy="25" r="10"/>
 <path d="M 10 40 L 30 40 A 10 10 0 0 1 50 40 Z"/>
 <path d="M 60 45 C 70 35 80 55 90 45"/>
 <g transform="translate(5, 0)"><rect x="80" y="0" width="5" height="5"/></g>
</svg>"""


def test_an_svg_in_millimetres_y_up(tmp_path):
    path = tmp_path / "logo.svg"
    path.write_text(SVG)
    d = drawing_import.read(str(path))
    assert [(tuple(round(x, 9) for x in c), round(r, 9)) for c, r, _ in d.circles] == [((70, -25), 10)]
    assert degrees(d) == [((40, -40), 10, 0, 180)]  # bulging up the page
    assert d.approximated == 0 and len(d.splines) == 1 and d.bounds() == pytest.approx((10, -47.886, 90, 0), abs=1e-3)  # the curve dips to 47.9 down the page
    sk = sketch()
    drawing_import.place(sk, d)
    assert sk.solve()
    areas = sorted(round(r.face.area, 3) for r in sk.regions())
    assert areas == sorted([25.0, 800.0, round(math.pi * 100, 3), round(math.pi * 50, 3)])  # the path closes back along its first line: a half disc
    pixels = tmp_path / "px.svg"
    pixels.write_text('<svg xmlns="http://www.w3.org/2000/svg"><line x1="0" y1="0" x2="96" y2="0"/></svg>')
    a, b, _ = drawing_import.read(str(pixels)).lines[0]
    assert math.dist(a, b) == pytest.approx(25.4)  # 96 px to the inch


def test_what_cannot_be_imported(tmp_path):
    for name, text, why in [("a.txt", "x", "only DXF and SVG"), ("b.dxf", "not a dxf", "couldn't be read"),
                            ("c.svg", '<svg xmlns="http://www.w3.org/2000/svg"/>', "no lines, circles")]:
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=why):
            drawing_import.read(str(tmp_path / name))


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(qapp, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    from rcad.app import MainWindow
    win = MainWindow()
    monkeypatch.setattr(win.picks, "tell", lambda title, text, wrong=True: warned.append(text))
    win.warned = warned
    return win


def test_import_into_a_sketch_scaled_and_moved(w, tmp_path):
    w.new_sketch()
    path = a_dxf(tmp_path)
    assert w.import_drawing(path)
    bar, sk = w.tool_bar, w.sketch
    assert bar.active and bar.choices["place"][1].current == "file" and len(sk.circles) == 1
    assert sk.points[sk.circles[0][0]] == pytest.approx([20, 10]) and w.view.sketch_sel
    bar.fields["scale"].setText("0.5")
    bar.fields["dx"].setText("10")
    assert sk.points[sk.circles[0][0]] == pytest.approx([20, 5]) and sk.circles[0][1] == pytest.approx(2.5)
    bar._cycle("place")  # centred on the origin
    x0, y0, x1, y1 = drawing_import.read(path).bounds()
    assert sk.points[sk.circles[0][0]] == pytest.approx([10 + 0.5 * (20 - (x0 + x1) / 2),
                                                         0.5 * (10 - (y0 + y1) / 2)])
    bar.finish()
    assert not bar.active and len(sk.circles) == 1 and "Imported plate.dxf" in w.statusBar().currentMessage()
    w.undo()
    assert w.sketch.circles == [] and w.sketch.lines == []


def test_cancel_and_a_new_sketch_from_the_model(w, tmp_path):
    path = tmp_path / "logo.svg"
    path.write_text(SVG)
    assert w.import_file(str(path))  # in the model: a new sketch, named after the file
    assert w.mode == "sketch" and w.doc.features[w.sketch_index].name == "logo"
    assert w.tool_bar.choices["place"][1].current == "centre"
    w.tool_bar.cancel()
    assert w.sketch.lines == [] and w.sketch.circles == []
    bad = tmp_path / "bad.dxf"
    bad.write_text("nope")
    assert not w.import_drawing(str(bad)) and "couldn't be read" in w.warned[-1]
