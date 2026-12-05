import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ezdxf
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rcad import dxf
from rcad.sketch import Sketch, standard_plane

from test_holes import plate


def drawing():
    """A 40 x 30 rectangle, a Ø10 hole, a quarter arc, and a construction centre line."""
    s = Sketch(standard_plane("XZ"))  # not on XY: the DXF is in the sketch's own coordinates
    s.add_rect(0, 0, 40, 30)
    s.add_circle(s.add_point(20, 15), 5)
    s.add_arc(s.add_point(60, 0), s.add_point(70, 0), s.add_point(60, 10))
    line = s.add_line(s.add_point(0, 15), s.add_point(40, 15))
    s.set_construction([("l", line)], True)
    return s


def entities(path):
    msp = ezdxf.readfile(str(path)).modelspace()
    return {t: [e for e in msp if e.dxftype() == t] for t in ("LINE", "CIRCLE", "ARC", "LWPOLYLINE")}


def test_lines_circles_and_arcs_come_out_as_themselves(tmp_path):
    path = tmp_path / "s.dxf"
    assert dxf.write(drawing(), str(path)) == {"lines": 5, "circles": 1, "arcs": 1, "splines": 0, "ellipses": 0, "texts": 0}
    doc = ezdxf.readfile(str(path))
    assert doc.units == ezdxf.units.MM
    e = entities(path)
    assert not e["LWPOLYLINE"]
    (circle,) = e["CIRCLE"]
    assert tuple(circle.dxf.center)[:2] == (20, 15) and circle.dxf.radius == 5
    (arc,) = e["ARC"]
    assert tuple(arc.dxf.center)[:2] == (60, 0) and arc.dxf.radius == 10
    assert (arc.dxf.start_angle, arc.dxf.end_angle) == pytest.approx((0, 90))  # counter-clockwise
    ends = sorted(tuple(sorted([tuple(l.dxf.start)[:2], tuple(l.dxf.end)[:2]])) for l in e["LINE"])
    assert ((0, 0), (40, 0)) in ends and ((0, 15), (40, 15)) in ends


def test_construction_geometry_is_on_its_own_dashed_layer(tmp_path):
    path = tmp_path / "s.dxf"
    dxf.write(drawing(), str(path))
    doc = ezdxf.readfile(str(path))
    lines = entities(path)["LINE"]
    on = {tuple(sorted([tuple(l.dxf.start)[:2], tuple(l.dxf.end)[:2]])): l.dxf.layer for l in lines}
    assert on[((0, 15), (40, 15))] == "Construction"
    assert {layer for k, layer in on.items() if k != ((0, 15), (40, 15))} == {"Sketch"}
    assert doc.layers.get("Construction").dxf.linetype == "DASHED"


def test_a_full_turn_arc_is_a_circle(tmp_path):
    s = Sketch(standard_plane("XY"))
    c, a = s.add_point(0, 0), s.add_point(5, 0)
    s.add_arc(c, a, a)
    dxf.write(s, str(tmp_path / "o.dxf"))
    e = entities(tmp_path / "o.dxf")
    assert len(e["CIRCLE"]) == 1 and not e["ARC"]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_export_from_the_history(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = plate()
    w.rebuild()
    w.refresh()
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: (asked.append(a[2]) or str(tmp_path / "out"), ""))
    assert w.export_sketch_dxf(0)
    assert asked == ["S.dxf"] and (tmp_path / "out.dxf").exists()
    assert w.statusBar().currentMessage() == "Exported S as DXF: 4 lines."
    assert len(entities(tmp_path / "out.dxf")["LINE"]) == 4
    assert not w.export_sketch_dxf(1)  # the extrusion: not a sketch
    texts = [a.text() for a in w.step_actions]
    assert "Export as DXF…" in texts
