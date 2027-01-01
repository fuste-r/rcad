"""Display styles (shaded with edges, shaded, hidden lines, wireframe; smooth shading) and picking
an edge's tangent chain or loop."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Axis, Box, Cylinder, fillet
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import display
from rcad.kernel import mesh_arrays, mesh_from_arrays


def rounded_block():
    b = Box(40, 30, 10)
    return fillet(b.edges().filter_by(Axis.Z), 5)


def _mesh(shape):
    return mesh_from_arrays(mesh_arrays(shape), shape)


def _top(m, z=5):
    return [k for k, e in enumerate(m.edges) if abs(e.mid[2] - z) < 1e-6]


def test_a_tangent_chain_goes_round_the_rounded_outline():
    m = _mesh(rounded_block())
    top = _top(m)
    assert len(top) == 8  # four lines and four rounded corners
    for k in top:
        assert m.tangent_chain(k) == sorted(top)
    upright = [k for k, e in enumerate(m.edges) if abs(e.mid[2]) < 4]
    assert m.tangent_chain(upright[0]) == [upright[0]]  # a seam where faces meet at the rounding: alone


def test_a_sharp_box_edge_has_no_chain_but_a_loop():
    m = _mesh(Box(20, 20, 20))
    e = _top(m, 10)[0]
    assert m.tangent_chain(e) == [e]
    assert sorted(m.edge_loop(e, toward=(0, 0, 1))) == sorted(_top(m, 10))
    side = m.edge_loop(e, toward=(0, -1, 0) if m.edges[e].mid[1] < 0 else (0, 1, 0)
                       if m.edges[e].mid[1] > 0 else (np.sign(m.edges[e].mid[0]), 0, 0))
    assert len(side) == 4 and side != sorted(_top(m, 10))  # round the side face instead


def test_a_hole_rim_is_a_loop_of_its_own():
    m = _mesh(Box(30, 30, 10) - Cylinder(5, 20))
    rim = next(k for k, e in enumerate(m.edges) if abs(e.mid[2] - 5) < 1e-6 and np.hypot(*e.mid[:2]) < 6)
    loop = m.edge_loop(rim, toward=(0, 0, 1))
    assert rim in loop and all(np.hypot(*m.edges[k].mid[:2]) < 6 for k in loop)


def test_smooth_normals_follow_the_surface_and_keep_edges_sharp():
    m = _mesh(Cylinder(10, 20))
    tri = m.verts[m.tris].astype(float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = display.smooth_normals(m.verts, m.tris, n, m.tri_face).reshape(-1, 3, 3)
    side = np.abs(n[:, 2]) < 1e-6  # the round side: each corner's normal points straight out from the axis
    p = tri[side].reshape(-1, 3)
    radial = np.c_[p[:, :2], np.zeros(len(p))]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    smooth_err = np.abs(np.einsum("ij,ij->i", s[side].reshape(-1, 3), radial) - 1).max()
    flat_err = np.abs(np.einsum("ij,ij->i", np.repeat(n[side], 3, axis=0), radial) - 1).max()
    assert smooth_err < flat_err / 5
    caps = np.abs(np.abs(n[:, 2]) - 1) < 1e-9  # the flat ends keep their own normal at the rim
    assert np.allclose(s[caps].reshape(-1, 3), np.repeat(n[caps], 3, axis=0), atol=1e-6)


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    class Quiet:
        def __init__(self, *a):
            pass

        def setValue(self, *a):
            pass

        def value(self, key, default=None):
            return default
    monkeypatch.setattr(display, "QSettings", Quiet)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    return win


def test_the_display_menu(w):
    v = w.view
    tab = lambda name: [a.text() for a in w.tool_line.groups[("model", name)].menu().actions()
                        if a.text() and not a.isSeparator()]
    assert tab("View") == ["⛶ Fit", "◧ Section"] + list(display.STYLES.values()) + [
        "Smooth shading", "Mute flat lines", "Show all lines", "Variable tags", "📷 Save image…"]
    assert tab("Inspect")[-4:] == ["📐 Draft analysis…", "🖨 Overhang analysis…", "▥ Wall thickness…", "↔ Clearance…"]
    w.display_style_actions["hidden_lines"].trigger()
    assert v.style == "hidden_lines" and w.display_style_actions["hidden_lines"].isChecked()
    w.smooth_action.trigger()
    assert v.smooth is False
    with pytest.raises(ValueError):
        w.set_display(style="cartoon")


@pytest.mark.parametrize("style", list(display.STYLES))
def test_each_style_draws(w, style):
    shape = rounded_block()
    v = w.view
    v.set_mesh(_mesh(shape))
    w.set_display(style=style, smooth=style != "shaded")
    assert v._norms is (v._flat_norms if style == "shaded" else v._smooth_norms)


def test_double_click_an_edge_and_the_more_buttons(w, monkeypatch):
    shape = rounded_block()
    m = _mesh(shape)
    w.doc.mesh = m
    w.view.set_mesh(m)
    top = _top(m)
    monkeypatch.setattr(w.view, "pick_edge", lambda x, y: top[0])
    w.on_double_click(0, 0, Qt.NoModifier)
    assert w.view.sel_edges == set(top)
    w.view.sel_edges = {top[0]}
    _, _, _, more, _ = w._quick_spec()
    labels = [m_[0] for m_ in more]
    assert "⤳ Tangent chain" in labels and "◯ Loop" in labels
    w.view.camera.look_at_plane((0, 0, 0), (0, 0, 1), (1, 0, 0))
    w.select_loop()
    assert w.view.sel_edges == set(top)  # the top face's outline: the same edges here
    straight = next(k for k in top if m._edge_shapes[k].geom_type.name == "LINE")
    w.view.sel_edges = {straight}
    w.select_tangent_chain()
    assert w.view.sel_edges == set(top)
