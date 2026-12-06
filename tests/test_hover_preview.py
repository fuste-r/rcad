"""Hover previews: resting the pointer on a tool's button shows dashed what it would do to the
selection (only the edges it adds), without touching the history; leaving the button clears it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.hover_preview import new_edges, tool_name
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    win.doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10)])
    win.rebuild()
    return win


def _top_edge(w):
    return next(i for i, e in enumerate(w.doc.mesh.edges) if abs(e.mid[2] - 10) < 1e-6)


def _top_face(w):
    return next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is not None and f.normal[2] > 0.9)


def test_names():
    assert tool_name("◐ Fillet") == "fillet" and tool_name("↕️ Push/Pull") == "push/pull"
    assert tool_name("⇱ Offset face") == "offset face"


def test_a_fillet_shows_its_rounded_edge_and_the_history_is_untouched(w):
    w.view.sel_edges = {_top_edge(w)}
    before = (len(w.doc.features), w.doc.part.volume)
    lines = w.hover_lines("◐ Fillet")
    curved = [p for p in lines if len(p) > 2]
    assert len(curved) == 2  # the round along the edge has an arc at each end
    for arc in curved:  # radius 1 round the edge's line
        assert np.ptp(arc[:, 2]) == pytest.approx(1, abs=1e-6)
    assert (len(w.doc.features), w.doc.part.volume) == before
    assert w.hover_lines("◺ Chamfer") and w.hover_lines("✥ Move") == []  # (moving changes no shape here)


def test_faces_push_pull_shell_and_a_region_extrude(w):
    w.view.sel_faces = {_top_face(w)}
    lines = w.hover_lines("↕️ Push/Pull")
    tops = {round(float(z), 6) for p in lines for z in p[:, 2]}
    assert 15.0 in tops  # pulled up the 5 it starts at
    assert w.hover_lines("◫ Shell") and w.hover_lines("⇡ Thicken")
    w.view.sel_faces = set()
    assert w.hover_lines("⇈ Extrude") == []  # no region picked
    sk = w.doc.features[0].sketch
    sk.selection = [(20.0, 15.0)]
    w.region_sketch = 0
    w._last_extrude = 4.0
    lines = w.hover_lines("⇈ Extrude")
    assert lines and min(float(p[:, 2].min()) for p in lines) == pytest.approx(4.0)  # up into the block: it cuts


def test_the_buttons_show_and_clear_it(w):
    w.view.sel_edges = {_top_edge(w)}
    w._refresh_quick()
    fillet = w.quick.buttons[0]
    assert fillet.property("label") == "◐ Fillet" and fillet.text() == "Fillet" and not fillet.icon().isNull()
    QApplication.sendEvent(fillet, QEnterEvent(fillet.rect().center(), fillet.rect().center(), fillet.rect().center()))
    assert w._hover_label == "◐ Fillet" and w._hover_timer.isActive()
    w.show_hover_preview()  # (what the timer does)
    assert w.view.hover_preview
    QApplication.sendEvent(fillet, QEvent(QEvent.Leave))
    assert w.view.hover_preview == [] and not w._hover_timer.isActive()
    # a tool in the ribbon: its preview while the pointer is on it
    modify = w.tool_line.groups[("model", "Modify")].menu()
    act = next(a for a in modify.actions() if a.text() == "◐ Fillet")
    act.hovered.emit()
    w.show_hover_preview()
    assert w.view.hover_preview
    w.ribbon.left.emit()  # (the pointer left its button)
    assert w.view.hover_preview == []


def test_new_edges_leaves_out_the_ones_already_there():
    from build123d import Solid
    box = Solid.make_box(10, 10, 10)
    assert new_edges(box, box) == []
    assert len(new_edges(None, box)) == 12
