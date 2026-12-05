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


def test_section_view_hatched_with_its_cutting_line():
    sheet = drawing.make_sheet(bracket(), section="front", title="S")
    section = next(v for v in sheet.views if v.name == "front")
    assert section.label == "Section A–A" and section.cut_faces
    assert "Section A–A" in [t[2] for t in sheet.texts] and [t[2] for t in sheet.texts].count("A") == 2
    hatching = drawing.hatch(section, 1.0)
    assert len(hatching) > 20
    cut = [ln for ln, style in sheet.lines if style == "cut"]
    assert len(cut) == 1
    top = next(v for v in sheet.views if v.name == "top")
    assert cut[0][0][1] == pytest.approx(cut[0][1][1]) and cut[0][0][1] == pytest.approx(top.at[1])  # across the top view's middle
    full = drawing.project(bracket(), "front")
    assert section.box == pytest.approx(full.box)  # lines up with the rest
    assert not section.hidden  # (a section shows what is cut, not hidden lines)
    svg = drawing.to_svg(sheet)
    assert 'stroke-dasharray="8 1.5 1 1.5"' in svg
    side = drawing.make_sheet(bracket(), section="right")
    assert "Section C–C" in [t[2] for t in side.texts]


def test_sheets_are_kept_in_the_project(monkeypatch, tmp_path):
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    w.doc = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    w.rebuild()
    w.mark_dirty(False)
    dlg = w.open_drawing()
    assert w.doc.drawings == [] and not w.dirty  # looking changes nothing
    dlg.section.setCurrentIndex(dlg.section.findData("front"))
    assert w.dirty and w.doc.drawings[0]["section"] == "front"
    assert any(v.label == "Section A–A" for v in dlg.sheet.views)
    dlg.add_sheet()
    dlg.paper.setCurrentText("A4")
    dlg.title_edit.setText("Second")
    assert [s["paper"] for s in w.doc.drawings] == ["A3", "A4"] and w.doc.drawings[1]["title"] == "Second"
    path = str(tmp_path / "d.rcad")
    w.doc.save(path)
    dlg.close()
    again = Document.load(path)
    assert [s["title"] for s in again.drawings] == ["Untitled", "Second"]
    w.doc = again
    w.rebuild()
    dlg = w.open_drawing()
    assert dlg.sheet_pick.count() == 2 and dlg.section.currentData() == "front"
    dlg.sheet_pick.setCurrentIndex(1)
    assert dlg.paper.currentText() == "A4" and dlg.sheet.paper == drawing.PAPERS["A4"]
    dlg.remove_sheet()
    assert len(w.doc.drawings) == 1
    dlg.remove_sheet()  # the last one stays
    assert len(w.doc.drawings) == 1
    dlg.close()
