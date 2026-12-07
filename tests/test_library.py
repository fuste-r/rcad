"""Standard parts: ISO screws, nuts, washers, dowel pins and ball bearings made to their sizes, put in
as components (into a selected hole), and their size and length changed afterwards."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import math

import numpy as np
import pytest
from build123d import Box, Cylinder, GeomType, Pos, Rot
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import imports, library
from rcad.kernel import Document, Feature


@pytest.mark.parametrize("kind", list(library.KINDS))
def test_every_size_makes_one_good_solid(kind):
    for size in library.sizes(kind):
        p = library.new_part(kind, size)
        s = library.make(p)
        assert len(s.solids()) == 1 and s.is_valid, (kind, size)


def test_the_sizes_are_the_standards():
    screw = library.make(library.new_part("hex_screw", "M8", 30))
    bb = screw.bounding_box()
    assert (bb.min.Z, bb.max.Z) == pytest.approx((-30, 5.3))  # shank down, head (k 5.3) up
    assert bb.max.Y - bb.min.Y == pytest.approx(13)  # 13 across flats
    nut = library.make(library.new_part("nut", "M8")).bounding_box()
    assert (nut.min.Z, nut.max.Z) == pytest.approx((0, 6.8))
    washer = library.make(library.new_part("washer", "M8"))
    assert washer.volume == pytest.approx(math.pi * (8 ** 2 - 4.2 ** 2) * 1.6, rel=1e-6)
    bearing = library.make(library.new_part("bearing", "608")).bounding_box()
    assert (bearing.max.X - bearing.min.X, bearing.min.Z, bearing.max.Z) == pytest.approx((22, -7, 0))
    assert library.new_part("hex_screw", "M6")["length"] == 20  # (about 3 diameters: 18 → the standard 20)
    assert library.new_part("pin", "Ø4", 13)["length"] == 13  # (any length typed is kept)
    assert library.lengths("nut", "M6") == [] and 16 in library.lengths("socket_screw", "M4")
    assert library.describe(library.new_part("socket_screw", "M4", 16)) == "Socket screw M4 × 16"


def test_into_a_hole_along_any_axis():
    block = Box(30, 30, 30) - Rot(0, 90, 0) * Cylinder(3.2, 40)  # a hole along X
    rims = [e for e in block.edges() if e.geom_type == GeomType.CIRCLE]
    right = next(e for e in rims if e.arc_center.X > 0)
    at, way = library.on_hole(block, right)
    assert at == pytest.approx([15, 0, 0]) and way == pytest.approx([-1, 0, 0])
    p = library.new_part("hex_screw", "M6", 25)
    p["at"], p["dir"] = at, way
    bb = library.placed(p).bounding_box()
    assert (bb.min.X, bb.max.X) == pytest.approx((15 - 25, 15 + 4))  # the shank in the hole, the head outside
    assert library.on_hole(block, next(e for e in block.edges() if e.geom_type == GeomType.LINE)) is None


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    plate = Box(40, 40, 8) - Pos(10, 0, 0) * Cylinder(3.2, 20)
    win.doc = Document([Feature("import", "Plate", imported={"name": "plate", "format": "step", "bodies": 1,
                                                              "brep": imports.pack(plate)})])
    win.rebuild()
    return win


def test_the_window_puts_a_screw_in_the_selected_hole_and_resizes_it(w):
    tool = w.library_tool
    rim = next(i for i, e in enumerate(w.doc.mesh._edge_shapes)
               if e.geom_type == GeomType.CIRCLE and e.arc_center.Z > 3.9)
    w.view.sel_edges = {rim}
    dlg = tool.open()
    assert "selected hole" in tool.where.text()
    tool.kind.setCurrentIndex(list(library.KINDS).index("socket_screw"))
    tool.size.setCurrentText("M6")
    tool.length.setCurrentText("16")
    tool._ok()
    assert not dlg.isVisible() and w.tool_bar.active
    w.tool_bar.finish()
    f = w.doc.features[-1]
    assert f.kind == "component" and f.name == "Socket screw M6 × 16" and f.imported["format"] == "library"
    assert f.label() == "Socket head cap screw (ISO 4762)"
    assert len(w.doc.part.solids()) == 2
    screw = min(w.doc.part.solids(), key=lambda s: s.volume).bounding_box()
    assert (screw.min.Z, screw.max.Z) == pytest.approx((4 - 16, 4 + 6))  # on the plate's top, down the hole
    assert (screw.min.X + screw.max.X) / 2 == pytest.approx(10)
    # changed afterwards: still in the hole
    w.edit_feature(w.features.item(1))
    w.tool_bar.set_values({"size": "M5", "length": 20.0})
    w.tool_bar.finish()
    assert f.name == "Socket screw M5 × 20" and f.imported["library"]["size"] == "M5"
    screw = min(w.doc.part.solids(), key=lambda s: s.volume).bounding_box()
    assert (screw.min.Z, screw.max.Z) == pytest.approx((4 - 20, 4 + 5))
    assert any("Socket" in n for _b, n in w.assembly.body_names())
    # without a hole picked: beside the model
    w.view.sel_edges = set()
    tool.insert("nut", "M6")
    w.tool_bar.finish()
    nut = w.doc.features[-1]
    assert nut.offset[0] > 20 and nut.name == "Nut M6"
    assert w.assembly.update_components() == []  or all("gone" not in n for n in w.assembly.update_components())


def test_threads_and_inch_sizes():
    plain = library.make(library.new_part("hex_screw", "M6", 20))
    threaded = library.make(library.new_part("hex_screw", "M6", 20, threads=True))
    assert threaded.is_valid and len(threaded.solids()) == 1 and 50 < plain.volume - threaded.volume < 200
    nut = library.new_part("nut", "1/4-20", threads=True)
    assert nut["threads"] and library.make(nut).is_valid
    assert "threads" not in library.new_part("washer", "M6", threads=True)  # (nothing to thread)
    # inch: UNC screws in inches, their sizes kept in mm
    p = library.new_part("socket_screw", "1/4-20")
    assert p["length"] == pytest.approx(0.75 * 25.4) and library.describe(p) == 'Socket screw 1/4-20 × 3/4"'
    bb = library.make(p).bounding_box()
    assert (bb.max.Z, bb.max.X - bb.min.X) == pytest.approx((0.25 * 25.4, 0.375 * 25.4))  # head as tall as d, 3/8 across
    washer = library.make(library.new_part("washer", "3/8-16")).bounding_box()
    assert washer.max.X - washer.min.X == pytest.approx(0.812 * 25.4)
    assert library.parse_length('1-1/4"') == pytest.approx(31.75) and library.parse_length("12") == 12
    assert library.length_words("1/4-20", 31.75) == '1-1/4"' and library.length_words("M6", 20) == "20"


def test_a_bolt_pattern_with_washers_and_nuts(w):
    plate = Box(60, 40, 8)
    for x in (-20, 0, 20):
        plate = plate - Pos(x, 10, 0) * Cylinder(3.2, 20)
    plate = plate - Pos(20, -10, 2) * Cylinder(3.2, 4)  # (a blind one: like them, but no nut fits)
    w.doc = Document([Feature("import", "Plate", imported={"name": "plate", "format": "step", "bodies": 1,
                                                            "brep": imports.pack(plate)})])
    w.rebuild()
    tool = w.library_tool
    rim = next(i for i, e in enumerate(w.doc.mesh._edge_shapes) if e.geom_type == GeomType.CIRCLE
               and abs(e.radius - 3.2) < 1e-6 and e.arc_center.Z > 3.9 and abs(e.arc_center.X + 20) < 1e-6)
    w.view.sel_edges = {rim}
    tool.open()
    assert tool.every.isEnabled() and "4 holes" in tool.every.text() and tool.nut.isEnabled()
    tool.dialog.reject()
    undo = len(w._undo)
    tool.insert("hex_screw", "M6", 10, every=False, washer=True, nut=True)
    assert len(w._undo) == undo + 1 and len(w.doc.features) == 5  # the plate; a screw, its washer, the far washer, a nut
    screw, washer, under, nut = w.doc.features[1:]
    spec = screw.imported["library"]
    # long enough: the washer (1.6), the plate (8), the far washer (1.6), the nut (5.2) and two turns
    assert spec["length"] == 20 and spec["lift"] == pytest.approx(1.6)
    solids = sorted(w.doc.part.solids(), key=lambda s: s.volume)
    assert len(solids) == 5 and not w.doc.errors
    nut_bb = imports.unpack(nut.imported["brep"]).bounding_box()
    assert (nut_bb.min.Z, nut_bb.max.Z) == pytest.approx((-4 - 1.6 - 5.2, -4 - 1.6))  # under the plate
    w.undo()
    assert len(w.doc.features) == 1
    # into every hole like it: one step, a screw in each
    w.view.sel_edges = {rim}
    f = tool.insert("socket_screw", "M6", 12, every=True)
    assert f.name == "Socket screw M6 × 12 ×4" and len(f.imported["library"]["also"]) == 3
    assert len(w.doc.part.solids()) == 5
    # resized: still in every hole
    w.edit_feature(w.features.item(1))
    w.tool_bar.set_values({"size": "M5"})
    w.tool_bar.finish()
    assert f.name == "Socket screw M5 × 12 ×4" and len(w.doc.part.solids()) == 5


def test_set_screws_shoulder_screws_and_inch_pins_and_bearings():
    s = library.make(library.new_part("set_screw", "M6", 10)).bounding_box()
    assert (s.min.Z, s.max.Z) == pytest.approx((-10, 0))  # all of it in the hole
    assert library.describe(library.new_part("set_screw", "M6", 10)) == "Set screw M6 × 10"
    p = library.new_part("shoulder_screw", "Ø8", 20)
    b = library.make(p).bounding_box()
    assert (b.min.Z, b.max.Z) == pytest.approx((-20 - 11, 5.5))  # head 5.5 up; shoulder 20, then the M6 11
    assert library.describe(p) == "Shoulder screw Ø8 × 20 (M6)" and 20 in library.lengths("shoulder_screw", "Ø8")
    pin = library.new_part("pin", '1/4"')
    assert library.diameter("pin", '1/4"') == pytest.approx(6.35) and library.describe(pin) == 'Dowel pin 1/4" × 3/4"'
    assert all((x / 25.4 * 16) == pytest.approx(round(x / 25.4 * 16)) for x in library.lengths("pin", '1/4"'))  # 1/16"s
    r8 = library.make(library.new_part("bearing", "R8")).bounding_box()
    assert (r8.max.X - r8.min.X, r8.min.Z) == pytest.approx((1.125 * 25.4, -0.25 * 25.4))
    assert library.describe(library.new_part("bearing", "R8")) == 'Bearing R8 (1/2"×1-1/8"×1/4")'
    assert library.describe(library.new_part("bearing", "608")) == "Bearing 608 (8×22×7)"


def test_fine_threads():
    from rcad import threads
    assert threads.pitch("M10x1.25") == 1.25 and threads.nominal("M10x1.25") == 10
    assert threads.size_words("M8x1") == "M8x1 fine" and "M8x1" in threads.SIZES
    rod = Cylinder(4, 12)
    face = next(f for f in rod.faces() if f.geom_type == GeomType.CYLINDER)
    assert threads.default_size(face) == "M8"  # (a fine pitch is only picked, never guessed)
    cut = threads.cut(rod, face, threads.new_thread("M8x1"))
    assert cut.is_valid and cut.volume < rod.volume
    screw = library.new_part("hex_screw", "M8x1")
    assert screw["size"] == "M8x1" and library.describe(screw) == "Hex screw M8x1 × 25"
    assert library.SCREWS["M8x1"]["s"] == 13  # (the coarse size's head)


@pytest.mark.parametrize("hole, kind, size", [
    (6.4, "hex_screw", "M6"), (6.6, "socket_screw", "M6"), (5.0, "socket_screw", "M6"),  # clearance; M6's tap drill
    (8.4, "nut", "M8"), (5.0, "set_screw", "M6"), (6.0, "pin", "Ø6"), (6.35, "pin", '1/4"'),
    (22.0, "bearing", "608"), (22.225, "bearing", "R6"), (8.0, "shoulder_screw", "Ø8"), (90.0, "pin", None)])
def test_the_size_that_fits_a_hole(hole, kind, size):
    assert library.fits_hole(kind, hole) == size


def test_the_picker_starts_at_the_size_that_fits_the_hole(w):
    tool = w.library_tool
    tool.last = {**library.new_part("socket_screw", "M3"), "every": False}
    rim = next(i for i, e in enumerate(w.doc.mesh._edge_shapes)
               if e.geom_type == GeomType.CIRCLE and e.arc_center.Z > 3.9)
    w.view.sel_edges = {rim}  # (a Ø6.4 hole)
    tool.open()
    assert tool.size.currentText() == "M6" and "M6 fits it" in tool.where.text()
    tool.kind.setCurrentIndex(list(library.KINDS).index("pin"))
    assert tool.size.currentText() == '1/4"'  # (6.35: nearer than Ø6)
    tool.dialog.reject()
