"""2D drawings: standard views with hidden lines, overall dimensions and hole sizes on a sheet with
a title block, scaled to fit, and saved as SVG, PDF and DXF."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Location
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import drawing


def bracket():
    holes = [Cylinder(3, 10, align=(Align.CENTER, Align.CENTER, Align.MIN)).moved(Location((x, 15, 0)))
             for x in (22, 32)]
    b = Box(40, 30, 10, align=(Align.MIN,) * 3) - holes[0] - holes[1]
    return b + Box(10, 30, 15, align=(Align.MIN,) * 3).moved(Location((0, 0, 10)))


def test_views_have_the_right_extents_and_hidden_lines():
    b = bracket()
    front, top, right = (drawing.project(b, n) for n in ("front", "top", "right"))
    size = lambda v: (v.box[2] - v.box[0], v.box[3] - v.box[1])
    assert size(front) == pytest.approx((40, 25)) and size(top) == pytest.approx((40, 30))
    assert size(right) == pytest.approx((30, 25))
    assert len(front.hidden) == 4  # the two holes' walls, seen through the base
    assert sorted(round(2 * r, 6) for _c, r in top.circles) == [6, 6]
    assert not drawing.project(b, "front", hidden=False).hidden


def test_sheet_layout_scale_dimensions_and_title():
    sheet = drawing.make_sheet(bracket(), paper="A3", title="Bracket")
    assert sheet.scale == 2  # the largest standard scale that fits
    at = {v.name: v.at for v in sheet.views}
    assert at["top"][0] == pytest.approx(at["front"][0]) and at["top"][1] > at["front"][1]  # third angle
    assert at["right"][1] == pytest.approx(at["front"][1]) and at["right"][0] > at["front"][0]
    words = [t[2] for t in sheet.texts]
    assert {"40", "25", "30", "2× Ø6", "Bracket", "2:1", "Front", "Top", "Right", "3D view"} <= set(words)
    first = drawing.make_sheet(bracket(), third_angle=False)
    at = {v.name: v.at for v in first.views}
    assert at["top"][1] < at["front"][1] and at["right"][0] < at["front"][0]  # first angle: the other way round
    plain = drawing.make_sheet(bracket(), names=("front",), scale=1, dimensions=False, hidden=False)
    assert plain.scale == 1 and not [ln for ln in plain.lines if ln[1] == "hidden"]
    assert "40" not in [t[2] for t in plain.texts]


def test_saving_svg_pdf_and_dxf(tmp_path):
    QApplication.instance() or QApplication([])
    sheet = drawing.make_sheet(bracket(), paper="A4", title="B & <c>")
    for ext in ("svg", "pdf", "dxf"):
        drawing.write(sheet, str(tmp_path / f"d.{ext}"))
    svg = (tmp_path / "d.svg").read_text()
    assert svg.startswith("<svg") and 'width="297mm"' in svg and "B &amp; &lt;c&gt;" in svg
    assert "stroke-dasharray" in svg
    assert (tmp_path / "d.pdf").read_bytes().startswith(b"%PDF")
    import ezdxf
    doc = ezdxf.readfile(str(tmp_path / "d.dxf"))
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert {"Visible", "Hidden", "Dimensions", "Border"} <= layers
    with pytest.raises(ValueError):
        drawing.write(sheet, str(tmp_path / "d.png"))


def test_drawing_window(monkeypatch, tmp_path):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    assert w.open_drawing() is None  # nothing to draw yet
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    w.doc = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    w.rebuild()
    dlg = w.open_drawing()
    assert dlg.sheet.scale == 2 and "Untitled" in [t[2] for t in dlg.sheet.texts]
    dlg.view_boxes["iso"].setChecked(False)
    dlg.paper.setCurrentText("A4")
    assert [v.name for v in dlg.sheet.views] == ["front", "top", "right"] and dlg.sheet.paper == (297, 210)
    assert dlg.save(str(tmp_path / "x.svg")) and (tmp_path / "x.svg").exists()
    dlg.close()
