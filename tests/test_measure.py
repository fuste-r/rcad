import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import measure
from rcad.app import MainWindow
from rcad.kernel import Feature
from rcad.sketch import Sketch, standard_plane
from rcad.units import INCH

from test_holes import drill, plate

R = 1.7  # an M3 clearance hole's radius
VOLUME = 40 * 30 * 10 - 2 * math.pi * R ** 2 * 10


def two_holes():
    doc = plate()
    drill(doc, at=(10.0, 8.0, 10.0))
    drill(doc, at=(30.0, 20.0, 10.0))
    return doc


def flat(doc, normal):
    return next(f for f in doc.part.faces() if f.geom_type.name == "PLANE"
                and np.allclose([f.normal_at().X, f.normal_at().Y, f.normal_at().Z], normal))


def line(doc, mid):
    return min((e for e in doc.part.edges() if e.geom_type.name == "LINE"),
               key=lambda e: np.linalg.norm(np.array([(e @ 0.5).X, (e @ 0.5).Y, (e @ 0.5).Z]) - mid))


def rims(doc):
    return sorted((e for e in doc.part.edges() if e.geom_type.name == "CIRCLE" and (e @ 0).Z > 9),
                  key=lambda e: e.arc_center.X)


def test_one_face_or_edge():
    doc = two_holes()
    assert measure.one(flat(doc, (0, 0, 1))) == [f"Area {round(1200 - 2 * math.pi * R ** 2, 3):g} mm²"]
    assert measure.one(rims(doc)[0]) == ["Ø 3.4 mm"]
    assert measure.one(line(doc, (20, 0, 10))) == ["Length 40 mm"]
    wall = next(f for f in doc.part.faces() if f.geom_type.name == "CYLINDER")
    assert measure.one(wall)[0] == "Ø 3.4 mm"


def test_two_faces_or_edges():
    doc = two_holes()
    top, bottom, right = flat(doc, (0, 0, 1)), flat(doc, (0, 0, -1)), flat(doc, (1, 0, 0))
    assert measure.pair(top, bottom) == ["Gap 10 mm"]
    assert measure.pair(top, right) == ["Distance 0 mm", "Angle 90°"]
    a, b = rims(doc)
    assert measure.pair(a, b) == [f"Centres {round(math.hypot(20, 12), 3):g} mm apart",
                                  f"Distance {round(math.hypot(20, 12) - 2 * R, 3):g} mm"]
    front, back = line(doc, (20, 0, 10)), line(doc, (20, 30, 0))
    assert measure.pair(front, back) == [f"Gap {round(math.hypot(30, 10), 3):g} mm"]  # parallel edges
    assert measure.pair(front, line(doc, (0, 15, 10)))[-1] == "Angle 90°"
    assert measure.pair(right, front)[-1] == "Angle 90°"  # the edge runs straight into the face


def test_an_angle_between_slanted_faces():
    doc = plate()
    s = Sketch(standard_plane("XZ"))
    a, b, c = s.add_point(0, 0), s.add_point(10, 0), s.add_point(0, 10)
    for p, q in ((a, b), (b, c), (c, a)):  # a right triangle: its long side slopes at 45°
        s.add_line(p, q)
    doc.features = [Feature("sketch", "T", sketch=s), Feature("extrude", sketch_ref=0, value=5)]
    doc.rebuild(0)
    slope = next(f for f in doc.part.faces() if abs(f.normal_at().X) > 0.1 and abs(f.normal_at().Z) > 0.1)
    assert measure.pair(slope, flat(doc, (0, 0, -1)))[-1] == "Angle 45°"


def test_bodies_and_units():
    doc = two_holes()
    assert measure.bodies(doc.part.solids()) == [f"Volume {round(VOLUME, 3):g} mm³",
                                                 measure.bodies(doc.part.solids())[1], "Size 40 × 30 × 10 mm"]
    vol, _, size = measure.bodies(doc.part.solids(), INCH)
    assert vol == f"Volume {round(VOLUME / 25.4 ** 3, 4):g} in³" and size == "Size 1.5748 × 1.1811 × 0.3937 in"
    three = [line(doc, (20, 0, 10)), line(doc, (0, 15, 10)), line(doc, (20, 30, 10))]
    assert measure.selection([], three, None) == ["Length 110 mm"]


# -- in the app: shown in the tag naming the selection

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_tag_shows_measurements(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.doc = two_holes()
    w.rebuild()
    w.refresh()
    m = w.doc.mesh
    top = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[2] > 0.9)
    bottom = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[2] < -0.9)
    w.view.sel_faces = {top, bottom}
    w._update_regions()
    assert w.sel_tag.text() == "2 faces — Gap 10 mm"
    rim = [i for i, e in enumerate(m._edge_shapes) if e.geom_type.name == "CIRCLE" and (e @ 0).Z > 9][:2]
    w.view.sel_faces, w.view.sel_edges = set(), set(rim)
    w._update_regions()
    assert w.sel_tag.text().startswith("2 edges — Centres 23.324 mm apart")
    w.view.sel_edges = set()
    w.view.sel_faces = set(range(len(m.faces)))  # the whole body
    w._update_regions()
    assert w.sel_tag.text().startswith("Body 1 — Volume") and "Size 40 × 30 × 10 mm" in w.sel_tag.text()
    w.unit_combo.setCurrentText("in")
    w.view.sel_faces = set(range(len(w.doc.mesh.faces)))
    w._update_regions()
    assert "Size 1.5748 × 1.1811 × 0.3937 in" in w.sel_tag.text()
