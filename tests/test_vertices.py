import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import construction, measure, refs
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.worker import Builder, apply_result

from test_holes import plate


def corner(doc, p):
    return next(v for v in doc.part.vertices() if np.allclose(refs._vec(v), p))


def built():
    doc = plate()
    doc.rebuild(0)
    return doc


# -- references to corners

def test_a_corner_is_found_again_after_it_moves_not_its_look_alike_below():
    doc = built()
    sig = refs.vertex_signature(refs.Topology(doc.part), corner(doc, (40, 30, 10)))
    doc.features[1].value = 4  # thinner: the top corner comes down to z = 4
    doc.features[1].version += 1
    doc.rebuild()
    v = refs.resolve_vertex(refs.Topology(doc.part), sig)
    assert refs._vec(v).tolist() == [40, 30, 4]  # not (40, 30, 0), the bottom corner under it


def test_a_plane_through_three_points_and_an_axis_through_two_follow_them():
    doc = built()
    topo = refs.Topology(doc.part)
    three = [refs.vertex_signature(topo, corner(doc, p)) for p in ((0, 0, 10), (40, 0, 10), (40, 30, 0))]
    doc.features.append(Feature("plane", "P", datum=construction.new_plane("points"), ref_sigs=three))
    two = [refs.vertex_signature(topo, corner(doc, p)) for p in ((0, 0, 0), (40, 30, 10))]
    doc.features.append(Feature("axis", "A", datum=construction.new_axis("points"), ref_sigs=two))
    doc.rebuild(0)
    assert doc.errors == {}
    n = np.asarray(doc.features[2].datum["at"]["normal"])
    assert np.allclose(np.abs(n), np.array([0, 10, 30]) / math.sqrt(1000))  # the slope across the plate
    assert np.allclose(doc.features[3].datum["at"]["dir"], np.array([40, 30, 10]) / math.sqrt(2600))
    assert doc.features[2].label() == "Plane through 3 points" and doc.features[3].label() == "Axis through 2 points"
    doc.features[1].value = 20  # thicker: the top corners go up, and the plane and axis with them
    doc.features[1].version += 1
    doc.rebuild()
    assert doc.errors == {} and doc.features[3].datum["at"]["point"] == pytest.approx([20, 15, 10])
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    apply_result(again, Builder().rebuild(again.to_dict()))  # the worker finds them too
    assert again.errors == {} and again.features[3].datum["at"]["point"] == pytest.approx([20, 15, 10])


def test_points_in_a_line_make_no_plane():
    doc = plate()
    doc.features[0].sketch.add_rect(50, 0, 60, 30)  # a second block along X: its front corners line up
    doc.rebuild(0)
    topo = refs.Topology(doc.part)
    three = [refs.vertex_signature(topo, corner(doc, p)) for p in ((0, 0, 10), (40, 0, 10), (60, 0, 10))]
    doc.features.append(Feature("plane", "P", datum=construction.new_plane("points"), ref_sigs=three))
    doc.rebuild(0)
    assert doc.errors[2] == "the three points are in a line"


def test_measuring_points():
    doc = built()
    a, b = corner(doc, (0, 0, 0)), corner(doc, (40, 30, 10))
    assert measure.points([b], []) == ["X 40 · Y 30 · Z 10 mm"]
    assert measure.points([a, b], []) == [f"Distance {round(math.sqrt(2600), 3):g} mm", "ΔX 40 ΔY 30 ΔZ 10 mm"]
    top = next(f for f in doc.part.faces() if f.normal_at().Z > 0.9)
    assert measure.selection([top], [], None, vertices=[a]) == ["Distance 10 mm"]


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.resize(900, 700)
    w.doc = built()
    w.rebuild()
    w.refresh()
    w.view.camera.look_at_plane((20, 15, 10), (0.3, -0.5, 0.8), (1, 0, 0), 120)  # from above, front right
    return w


def _screen(w, p):
    return w.view.camera.project(np.array([p], float), w.view.width(), w.view.height())[0]


def test_click_corners_measure_them_and_make_an_axis(qapp, monkeypatch):
    w = _window(monkeypatch)
    m = w.doc.mesh
    k = {tuple(np.round(p, 6)): i for i, p in enumerate(m.points)}
    near, far = k[(40.0, 0.0, 10.0)], k[(0.0, 30.0, 10.0)]
    x, y = _screen(w, m.points[near])
    assert w.view.pick_vertex(x + 3, y) == near  # a corner wins over its edges, close to it
    assert w.view.pick_vertex(*_screen(w, m.points[k[(0.0, 30.0, 0.0)]])) is None  # behind the block
    w.on_click(x + 3, y, Qt.LeftButton, Qt.NoModifier)
    assert w.view.sel_verts == {near} and w.sel_tag.text() == "Point — X 40 · Y 0 · Z 10 mm"
    w.on_click(*_screen(w, m.points[far]), Qt.LeftButton, Qt.ControlModifier)
    assert w.view.sel_verts == {near, far}
    assert w.sel_tag.text() == f"2 points — Distance 50 mm · ΔX 40 ΔY 30 ΔZ 0 mm"
    assert w.quick.labels() == ["⟋ Axis"]
    w.construct_axis()
    w.tool_bar.finish()
    assert w.doc.features[2].kind == "axis" and w.doc.features[2].datum["type"] == "points"
    w.on_click(10, 10, Qt.LeftButton, Qt.NoModifier)  # empty space: nothing selected
    assert not w.view.sel_verts


def test_a_short_edge_is_still_picked_along_its_length(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.doc.features.append(Feature("chamfer", value=1.0, edges=[(20.0, 0.0, 10.0)]))
    w.rebuild()
    w.refresh()
    w.view.camera.look_at_plane((20, 15, 10), (0.3, -0.5, 0.8), (1, 0, 0), 400)  # far: the chamfer's ends are tiny
    m = w.doc.mesh
    short = next(i for i, e in enumerate(m._edge_shapes)
                 if e.geom_type.name == "LINE" and e.length < 1.5 and (e @ 0.5).X > 39)
    a, b = (_screen(w, q) for q in m.edges[short].polyline[[0, -1]])
    assert np.linalg.norm(b - a) < 7  # both of its corners are within reach of its middle
    assert w.view.pick_corner_or_edge(*((a + b) / 2)) == (None, short)
    assert w.view.pick_corner_or_edge(*a)[0] is not None  # right on a corner: the corner


def test_three_corners_make_a_plane(qapp, monkeypatch):
    w = _window(monkeypatch)
    m = w.doc.mesh
    k = {tuple(np.round(p, 6)): i for i, p in enumerate(m.points)}
    w.view.sel_verts = {k[(0.0, 0.0, 10.0)], k[(40.0, 0.0, 10.0)], k[(40.0, 30.0, 10.0)]}
    w._update_regions()
    assert w.quick.labels() == ["▱ Plane"]
    w.construct_plane()
    assert "base" not in w.tool_bar.choices
    w.tool_bar.finish()
    assert w.doc.features[2].datum["at"]["origin"][2] == pytest.approx(10)
