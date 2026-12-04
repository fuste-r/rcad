"""The section view: a display-only cut along a plane, set in the settings bar or by its arrow."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import section_view

from test_holes import plate


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.resize(1000, 700)
    w.doc = plate()  # 40 x 30 x 10
    w.rebuild()
    w.refresh()
    return w


def sec(w):
    s = w.view.section
    return None if s is None else (np.round(s["origin"], 6).tolist(), np.round(s["normal"], 6).tolist())


def test_open_change_keep_and_turn_off(win):
    w = win
    w.section_view()
    bar = w.tool_bar
    assert bar.active and sec(w) == ([0, 0, 5], [0, 0, 1])  # XY through the model's middle
    bar._cycle("plane")  # XZ: through the middle again
    assert sec(w) == ([0, 15, 0], [0, 1, 0]) and bar.fields["offset"].value() == pytest.approx(15)
    bar.fields["offset"].setText("10")
    bar._cycle("flip")
    assert sec(w) == ([0, 10, 0], [0, -1, 0])
    bar.finish()
    assert sec(w) == ([0, 10, 0], [0, -1, 0])  # stays on
    n = len(w.doc.features)
    w.cancel()  # Esc with nothing selected: off
    assert w.view.section is None and len(w.doc.features) == n  # nothing in the history
    w.section_view()  # opens where it was left
    assert sec(w) == ([0, 10, 0], [0, -1, 0])
    w.tool_bar.cancel()  # ✕: off
    assert w.view.section is None


def test_on_a_selected_face(win):
    w = win
    m = w.doc.mesh
    side = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[0] > 0.9)  # x = 40
    w.view.sel_faces = {side}
    w.section_view()
    assert w.tool_bar.choices["plane"][1].current == "picked" and sec(w) == ([40, 15, 5], [1, 0, 0])
    w.tool_bar.fields["offset"].setText("-12")
    assert sec(w) == ([28, 15, 5], [1, 0, 0])
    w.tool_bar.finish()


def test_picking_passes_through_what_is_cut_away(win):
    w = win
    v, m = w.view, w.doc.mesh
    down = (np.array([20.0, 15.0, 50.0]), np.array([0.0, 0.0, -1.0]))
    k, _ = v._ray(*down)
    assert m.faces[m.tri_face[k]].normal[2] > 0.9  # the top face
    v.section = {"origin": np.array([0, 0, 5.0]), "normal": np.array([0, 0, 1.0])}
    k, t = v._ray(*down)
    assert m.faces[m.tri_face[k]].normal[2] < -0.9 and t == pytest.approx(50)  # the bottom, seen from inside
    top = next(i for i, e in enumerate(m.edges) if np.all(np.asarray(e.polyline)[:, 2] > 9.99))
    x, y = v.camera.project(np.asarray(m.edges[top].mid, float).reshape(1, 3), v.width(), v.height())[0][:2]
    v.section = None
    assert v._edge_hit(x, y)[0] == top
    v.section = {"origin": np.array([0, 0, 5.0]), "normal": np.array([0, 0, 1.0])}
    hit = v._edge_hit(x, y)
    assert hit is None or hit[0] != top  # cut away: not pickable


def test_drag_the_arrow(win):
    w = win
    w.section_view()
    v = w.view
    base, tip = section_view.handle(v)
    a, b = v.camera.project(np.array([base, tip]), v.width(), v.height())[:, :2]
    assert section_view.near_handle(v, *b) and not section_view.near_handle(v, b[0] + 40, b[1])
    end = b + (b - a)  # one arrow's length further along it
    assert section_view.drag_amount(v, b, end) == pytest.approx(float(np.linalg.norm(tip - base)), rel=1e-3)

    def mouse(kind, p):
        return QMouseEvent(kind, QPointF(*p), QPointF(*p), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)

    before = w.tool_bar.fields["offset"].value()
    v.mousePressEvent(mouse(QMouseEvent.MouseButtonPress, b))
    v.mouseMoveEvent(mouse(QMouseEvent.MouseMove, (b + (b - a) * 0.5)))
    v.mouseReleaseEvent(mouse(QMouseEvent.MouseButtonRelease, (b + (b - a) * 0.5)))
    moved = w.tool_bar.fields["offset"].value() - before
    assert moved == pytest.approx(0.5 * float(np.linalg.norm(tip - base)), rel=1e-3)
    assert sec(w)[0][2] == pytest.approx(5 + moved)
    w.tool_bar.finish()
    w.drag_section(-2.0)  # with the bar put away, the cut still moves
    assert sec(w)[0][2] == pytest.approx(3 + moved)
