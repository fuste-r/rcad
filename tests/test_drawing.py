"""2D drawings: standard views with hidden lines, overall dimensions and hole sizes on a sheet with
a title block, scaled to fit, and saved as SVG, PDF and DXF."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Location, Pos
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
    assert {"40", "25", "30", "2× Ø6 THRU", "Bracket", "2:1", "Front", "Top", "Right", "3D view"} <= set(words)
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


def test_clip_to_a_circle():
    line = np.array([(-10.0, 0.0), (10.0, 0.0)])
    (piece,) = drawing.clip_circle(line, (0, 0), 4)
    assert piece[0] == pytest.approx((-4, 0)) and piece[-1] == pytest.approx((4, 0))
    assert drawing.clip_circle(line, (0, 20), 4) == []
    bend = np.array([(-10.0, 0.0), (0.0, 0.0), (0.0, 10.0)])  # one piece round the corner
    (piece,) = drawing.clip_circle(bend, (0, 0), 3)
    assert len(piece) == 3 and piece[-1] == pytest.approx((0, 3))


def test_section_off_the_middle_details_and_hand_dimensions():
    part = Box(60, 40, 20) - Pos(15, 0, 0) * Cylinder(5, 30)
    mid = drawing.make_sheet(part, section="front")
    s = drawing.make_sheet(part, section="front", section_at=-15.0,
                           details=[{"view": "top", "at": [15, 0, 10], "r": 8, "zoom": 3}],
                           dims=[{"view": "front", "a": [-30, -20, -10], "b": [30, -20, 10], "at": [0, 0, 25]},
                                 {"view": "top", "a": [-30, -20, 10], "b": [30, 20, 10], "at": [0, 30, 0],
                                  "kind": "aligned"}])
    cut = lambda sheet: next(p for p, style in sheet.lines if style == "cut")
    top = next(v for v in s.views if v.name == "top")
    top_of = lambda sheet: next(v for v in sheet.views if v.name == "top")
    rise = lambda sheet: (cut(sheet)[0][1] - top_of(sheet).at[1]) / sheet.scale
    assert rise(s) - rise(mid) == pytest.approx(15)  # 15 mm back: up the top view
    section = next(v for v in s.views if v.name == "front")
    assert not section.dims_off and section.cut_at[1] == pytest.approx(15)
    detail = next(v for v in s.views if v.parent)
    assert detail.label == "Detail F (3:1)" and detail.parent == "top" and detail.zoom == 3
    assert len(detail.circles) == 1 and detail.at[0] > top.at[0]  # the hole, in a column to the right
    texts = [t[2] for t in s.texts]
    assert "F" in texts and "Ø10 THRU" in texts and "72.11" in texts and texts.count("60") >= 3
    aligned = next(t for t in s.texts if t[2] == "72.11")
    assert aligned[5] == pytest.approx(math.degrees(math.atan2(40, 60)))
    assert drawing.section_offset(part, "front", (0, 12, 0), (0, 1, 0)) == pytest.approx(-12)
    assert drawing.section_offset(part, "front", (0, 0, 0), (1, 0, 0)) is None
    with pytest.raises(ValueError, match="misses"):
        drawing.make_sheet(part, section="front", section_at=50)
    smaller = Box(50, 40, 20)  # the model changed: the dimension's ends are off its corners
    s = drawing.make_sheet(smaller, dims=[{"view": "front", "a": [-30, -20, -10], "b": [30, -20, 10],
                                          "at": [0, 0, 25]}])
    assert next(v for v in s.views if v.name == "front").dims_off == 1 and "60 ?" in [t[2] for t in s.texts]


def test_placing_dimensions_and_details_in_the_window(monkeypatch):
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    from rcad.construction import new_plane
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    w.doc = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=10),
                      Feature("plane", "Back", datum={**new_plane("offset", "XZ"), "dist": -10.0})])
    w.rebuild()
    assert not w.doc.errors, w.doc.errors
    dlg = w.open_drawing()
    dlg.dims.setChecked(False)
    front = next(v for v in dlg.sheet.views if v.name == "front")
    corners = front.corners()
    a = min(corners, key=lambda p: (p[0], p[1]))
    b = max(corners, key=lambda p: (p[0], -p[1]))
    on = lambda v, p: tuple(v.paper([p], dlg.sheet.scale)[0])
    dlg.start_picking("dim")
    dlg.on_paper_click(*(np.asarray(on(front, a)) + 1.0))  # near enough: snaps to the corner
    dlg.on_paper_click(*on(front, b))
    assert len(dlg.preview.marks) == 2
    dlg.on_paper_click(*on(front, (0, -12)))
    (dm,) = w.doc.drawings[0]["dims"]
    assert dm["view"] == "front" and dm["kind"] == "auto" and dlg.picking is None
    assert "40" in [t[2] for t in dlg.sheet.texts]
    top = next(v for v in dlg.sheet.views if v.name == "top")
    dlg.zoom.setCurrentIndex(dlg.zoom.findData(4))
    dlg.start_picking("detail")
    dlg.on_paper_click(*on(top, (20, 15)))  # the corner at x 40, y 30
    dlg.on_paper_click(*on(top, (20, 10)))
    (dt,) = w.doc.drawings[0]["details"]
    assert dt["r"] == pytest.approx(5) and dt["zoom"] == 4 and dt["at"][:2] == pytest.approx([40, 30])
    assert any(v.label == "Detail F (4:1)" for v in dlg.sheet.views)
    assert dlg.added.count() == 2
    dlg.added.setCurrentRow(0)
    dlg.zoom.setCurrentIndex(dlg.zoom.findData(2))
    assert w.doc.drawings[0]["details"][0]["zoom"] == 2
    dlg.section.setCurrentIndex(dlg.section.findData("front"))
    assert dlg.through.count() == 2 and dlg.through.itemText(1) == "Back"
    dlg.through.setCurrentIndex(1)
    dlg.section_at.setValue(5.0)
    o = dlg.options()
    assert o["section_at"] == pytest.approx(5 + 5)  # (the plane at y 10 is 5 in front of the middle)
    assert dlg.sheet.views[0].cut_at[1] == pytest.approx(5)
    dlg.added.setCurrentRow(1)
    dlg.remove_added()
    assert w.doc.drawings[0]["dims"] == [] and dlg.added.count() == 1
    dlg.close()


def _picked(part, view_name, sheet, p3, kind=None):
    v = next(v for v in sheet.views if v.name == view_name)
    reach = 3 / sheet.scale
    if kind is None:
        return v, drawing.pick_corner(part, v, v.to_view(p3), reach)
    return v, drawing.pick_edge(part, v, v.to_view(p3), reach, kind)


def test_dimensions_follow_the_model_and_radius_diameter_angle():
    from build123d import Align, Pos
    from rcad import refs
    low = (Align.MIN,) * 3
    part = Box(60, 40, 20, align=low) - Pos(20, 20, 0) * Cylinder(5, 50)
    s = drawing.make_sheet(part)
    _v, (ra, a) = _picked(part, "top", s, (0, 0, 20))
    _v, (rb, b) = _picked(part, "top", s, (60, 40, 20))
    assert rb["vertex"]["at"] == pytest.approx([60, 40, 20])  # the top corner, not the one under it
    _v, (sig, circle) = _picked(part, "top", s, (25, 20, 20), "circle")
    _v, (sa, ea) = _picked(part, "top", s, (30, 0, 20), "line")
    _v, (sb, eb) = _picked(part, "top", s, (60, 20, 20), "line")
    centre, _axis, r = refs._circle(circle)
    line = lambda e: [list(tuple(e @ 0)), list(tuple(e @ 1))]
    dims = [{"view": "top", "kind": "auto", "a": list(a), "b": list(b), "at": [30, 50, 20], "ra": ra, "rb": rb},
            {"view": "top", "kind": "radius", "edge": sig, "a": list(centre), "r": r, "at": [35, 35, 20]},
            {"view": "top", "kind": "diameter", "edge": sig, "a": list(centre), "r": r, "at": [5, 35, 20]},
            {"view": "top", "kind": "angle", "ea": sa, "eb": sb, "la": line(ea), "lb": line(eb), "at": [50, 8, 20]}]
    texts = lambda sheet: [t[2] for t in sheet.texts]
    s = drawing.make_sheet(part, dims=dims, dimensions=False)
    assert {"60", "R5", "Ø10", "90°"} <= set(texts(s))
    longer = Box(80, 40, 20, align=low) - Pos(20, 20, 0) * Cylinder(7, 50)  # the model changed
    s = drawing.make_sheet(longer, dims=dims, dimensions=False)
    assert {"80", "R7", "Ø14", "90°"} <= set(texts(s)) and not any(v.dims_off for v in s.views)
    gone = Box(80, 40, 20, align=low)  # the hole is gone: its sizes stay where they were, marked
    s = drawing.make_sheet(gone, dims=dims, dimensions=False)
    assert {"R5 ?", "Ø10 ?"} <= set(texts(s)) and sum(v.dims_off for v in s.views) == 2


def test_picking_radius_and_angle_dimensions_in_the_window():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    sk.add_circle(sk.add_point(20, 15), 5)
    w.doc = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    w.rebuild()
    dlg = w.open_drawing()
    dlg.dims.setChecked(False)
    top = next(v for v in dlg.sheet.views if v.name == "top")
    on = lambda p3: tuple(top.paper([top.to_view(p3)], dlg.sheet.scale)[0])
    dlg.dim_kind.setCurrentIndex(dlg.dim_kind.findData("diameter"))
    dlg.start_picking("dim")
    dlg.on_paper_click(*on((20, 13, 10)))  # inside, off the rim: not a circle
    assert dlg.picks == [] and "circle" in dlg.status.text()
    dlg.on_paper_click(*on((25, 15, 10)))
    dlg.on_paper_click(*on((35, 25, 10)))
    (dm,) = w.doc.drawings[0]["dims"]
    assert dm["kind"] == "diameter" and dm["r"] == pytest.approx(5) and "Ø10" in [t[2] for t in dlg.sheet.texts]
    dlg.dim_kind.setCurrentIndex(dlg.dim_kind.findData("angle"))
    dlg.start_picking("dim")
    dlg.on_paper_click(*on((10, 0, 10)))
    dlg.on_paper_click(*on((0, 10, 10)))
    dlg.on_paper_click(*on((6, 6, 10)))
    dm = w.doc.drawings[0]["dims"][1]
    assert dm["kind"] == "angle" and dm["x"][:2] == pytest.approx([0, 0], abs=1e-6)
    assert "90°" in [t[2] for t in dlg.sheet.texts]
    dlg.dim_kind.setCurrentIndex(0)
    dlg.start_picking("dim")
    dlg.on_paper_click(*on((0, 0, 10)))
    dlg.on_paper_click(*on((40, 30, 10)))
    dlg.on_paper_click(*on((20, 40, 10)))
    dm = w.doc.drawings[0]["dims"][2]
    assert dm["ra"]["vertex"]["at"][2] == pytest.approx(10) and "40" in [t[2] for t in dlg.sheet.texts]
    dlg.close()


def test_a_section_along_a_plane_at_an_angle():
    import math
    from build123d import Align, Pos
    low = (Align.MIN,) * 3
    part = Box(60, 40, 20, align=low) - Pos(20, 20, 0) * Cylinder(5, 50)
    n = (math.sin(math.radians(30)), -math.cos(math.radians(30)), 0.0)  # upright, turned 30° from the front
    s = drawing.make_sheet(part, section="plane", section_along=((20, 20, 10), n),
                           details=[{"view": "section", "at": [20, 20, 10], "r": 6, "zoom": 2}])
    sec = next(v for v in s.views if v.name == "section")
    top = next(v for v in s.views if v.name == "top")
    assert sec.label == "Section A–A" and len(sec.cut_faces) == 2  # through the hole: two cut faces
    assert sec.at[0] > max(v.at[0] for v in s.views if v.name in drawing.VIEWS)  # in the column on the right
    eye = np.cross(sec.frame[1], sec.frame[2])
    assert eye == pytest.approx(n)
    ends = next(p for p, style in s.lines if style == "cut")  # its cutting line is on the top view, at 30°
    d = ends[1] - ends[0]
    assert abs(math.degrees(math.atan2(d[1], d[0])) % 180 - 30) < 1e-6
    x0, y0 = top.paper([top.box[:2]], s.scale)[0]
    x1, y1 = top.paper([top.box[2:]], s.scale)[0]
    assert x0 - 10 < ends[:, 0].min() and ends[:, 0].max() < x1 + 10
    assert any(v.parent == "section" for v in s.views)  # a detail of it
    misses = (100, 20, 10)
    with pytest.raises(ValueError, match="misses"):
        drawing.make_sheet(part, section="plane", section_along=(misses, n))


def test_choosing_a_plane_at_an_angle_in_the_window():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    from rcad.construction import new_plane
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    w.doc = Document([Feature("sketch", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    w.rebuild()
    from rcad.refs import Topology, edge_signature
    upright = min(w.doc.part.edges(), key=lambda e: np.linalg.norm(np.subtract(tuple(e @ 0.5), (0, 0, 5))))
    edge = edge_signature(Topology(w.doc.part), upright)  # turned 30° about the block's front left upright
    w.doc.features.append(Feature("plane", "Slant", datum={**new_plane("angle", "XZ"), "angle": -30.0},
                                  ref_sigs=[edge]))
    w.rebuild()
    assert not w.doc.errors, w.doc.errors
    dlg = w.open_drawing()
    dlg.section.setCurrentIndex(dlg.section.findData("plane"))
    assert dlg.through.count() == 1 and dlg.through.itemText(0) == "Slant"
    assert any(v.name == "section" for v in dlg.sheet.views), dlg.status.text()
    assert w.doc.drawings[0]["section_plane"] == 2
    dlg.close()


def holed_block():
    """A block 100 × 40 × 12 with a plain through hole, a blind one, a counterbored and a countersunk one."""
    from rcad import holes
    from build123d import Plane
    part = Box(100, 40, 12, align=(Align.MIN,) * 3)
    for x, size, kind, through in [(15, "M6", "plain", True), (35, "M6", "plain", False), (55, "M6", "cbore", True),
                                   (75, "M8", "csink", True)]:
        h = holes.new_hole(size, kind)
        h["through"], h["depth"] = through, 8.0
        part = part - holes.cutter(h, (x, 20, 12), (0, 0, 1), 12.0)
    return part


def test_holes_are_called_out_as_they_are():
    part = holed_block()
    found = sorted(drawing.find_holes(part), key=lambda h: h["p"][0])
    assert [(round(h["d"], 3), h["through"], round(h["depth"], 3)) for h in found] == [
        (6.6, True, 12), (6.6, False, 8), (6.6, True, 12), (9, True, 12)]
    assert found[2]["cb"] == pytest.approx((11, 6)) and found[3]["cs"] == pytest.approx((17.3, 90))
    assert all(np.allclose(h["u"], (0, 0, -1)) and h["p"][2] == pytest.approx(12) for h in found)  # from the top, in
    texts = [t[2] for t in drawing.make_sheet(part).texts]
    for words in ("Ø6.6 THRU", "Ø6.6 DEEP 8", "⌴ Ø11 DEEP 6", "Ø9 THRU", "⌵ Ø17.3 × 90°"):
        assert words in texts, words
    assert "Ø11" not in texts and "Ø17.3" not in texts  # (a counterbore's circle is part of its hole's callout)
    inch = [t[2] for t in drawing.make_sheet(part, units="in").texts]
    assert "Ø0.26 THRU" in inch
    # an inside fillet is a concave round too, but not a hole
    from build123d import fillet
    l_shape = Box(30, 20, 10, align=(Align.MIN,) * 3) + Box(10, 20, 30, align=(Align.MIN,) * 3)
    inner = [e for e in l_shape.edges() if abs(e.center().X - 10) < 1e-6 and abs(e.center().Z - 10) < 1e-6]
    assert drawing.find_holes(fillet(inner, 3)) == []


def test_threads_centre_lines_and_notes():
    part = holed_block()
    tapped = {"p": np.array([15.0, 20.0, 12.0]), "u": np.array([0.0, 0.0, -1.0]), "r": 3.3, "words": "M8x1.25",
              "length": 0.0, "external": False}
    texts = [t[2] for t in drawing.make_sheet(part, threads=[tapped]).texts]
    assert "M8x1.25 THRU" in texts and "2× Ø6.6 THRU" not in texts  # (the tapped one isn't a plain Ø6.6 now)
    assert drawing.callout({"through": False, "depth": 15.0, "d": 6.8, "cb": None, "cs": None},
                           {**tapped, "length": 12.0}, 6.8, "mm") == ["M8x1.25 DEEP 12", "Ø6.8 DEEP 15"]
    assert drawing.callout(None, {**tapped, "external": True, "length": 20.0}, 8.0, "mm") == ["M8x1.25 × 20"]
    s = drawing.make_sheet(part, notes="Break sharp edges\n\nAnodise black")
    centre = [p for p, style in s.lines if style == "centre"]
    top = next(v for v in s.views if v.name == "top")
    assert len(centre) >= 2 * len(top.circles) + 4  # a cross on each circle; a line along each hole in front
    texts = [t[2] for t in s.texts]
    assert "NOTES" in texts and "1. Break sharp edges" in texts and "2. Anodise black" in texts
    plain = drawing.make_sheet(part, centre_lines=False)
    assert not [p for p, style in plain.lines if style == "centre"] and "NOTES" not in [t[2] for t in plain.texts]
    callouts = [t for t in s.texts if "THRU" in t[2] or "DEEP" in t[2]]
    boxes = [(t[0] if t[4] == "start" else t[0] - drawing.text_width(t[2], t[3]), t[1],
              (t[0] + drawing.text_width(t[2], t[3])) if t[4] == "start" else t[0], t[1] + t[3]) for t in callouts]
    for i, a in enumerate(boxes):  # (no callout written over another)
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a, b)


def test_a_threaded_hole_is_called_out_in_the_window(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad import imports
    from rcad.app import MainWindow
    from rcad.kernel import Document, Feature
    w = MainWindow()
    w.doc = Document([Feature("import", "Block", imported={"name": "b", "format": "step", "bodies": 1,
                                                           "brep": imports.pack(holed_block())})])
    w.rebuild()
    wall = next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is None
                and abs(f.center[0] - 15) < 4 and abs(f.center[1] - 20) < 4)
    w.view.sel_faces = {wall}
    w.thread()
    w.tool_bar.finish()
    assert w.doc.features[-1].thread["axis"] and not w.doc.errors
    dlg = w.open_drawing()
    texts = [t[2] for t in dlg.sheet.texts]
    assert any(t.startswith("M8x1.25 THRU") for t in texts), texts
    dlg.notes.setPlainText("Deburr")
    assert w.doc.drawings[0]["notes"] == "Deburr" and "1. Deburr" in [t[2] for t in dlg.sheet.texts]
    dlg.centre_box.setChecked(False)
    assert w.doc.drawings[0]["centre_lines"] is False
    dlg.close()
