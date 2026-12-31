"""A tool started without the right selection asks for it on a card and waits, instead of a message box."""
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def rect(x0, y0, x1, y1, round_at=None):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(x0, y0, x1, y1)
    if round_at:
        sk.add_circle(sk.add_point(*round_at[:2]), round_at[2])
    return sk


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])

    def box(*a, **k):
        raise AssertionError(f"a message box: {a[2]}")
    monkeypatch.setattr(QMessageBox, "information", box)
    monkeypatch.setattr(QMessageBox, "warning", box)
    w = MainWindow()
    w.resize(1300, 900)
    w.view.resize(1000, 700)
    # a 40 x 30 x 10 plate, and a rod of radius 5 beside it: two bodies
    rod = Sketch(standard_plane("XY"))
    rod.add_circle(rod.add_point(60, 15), 5)
    w.doc = Document([Feature("sketch", "Plate", sketch=rect(0, 0, 40, 30), visible=False), Feature("extrude", sketch_ref=0, value=10.0),
                      Feature("sketch", "Rod", sketch=rod, visible=False),
                      Feature("extrude", sketch_ref=2, value=20.0, new_body=True)])
    w.rebuild()
    assert not w.doc.errors and len(w.doc.part.solids()) == 2
    w.view.planes_on = set()
    w.view.camera.look_at_plane((30, 15, 5), (0.3, -0.6, 0.75), (1, 0.5, 0), 170)
    return w


def at(w, p):
    q = w.view.camera.project(np.array([p], float), w.view.width(), w.view.height())[0]
    return QPoint(int(round(q[0])), int(round(q[1])))


def click(w, p, mods=Qt.NoModifier):
    QTest.mouseClick(w.view, Qt.LeftButton, mods, at(w, p))


TOP, FRONT_EDGE, RIGHT_EDGE = (20, 15, 10), (20, 0, 10), (40, 15, 10)
ROD_TOP, EMPTY = (60, 15, 20), (20, -60, 0)


def test_fillet_waits_for_edges_and_goes_on_with_enter(win):
    w = win
    w.fillet()
    p = w.picks
    assert p.asking and not p.isHidden() and p.title.text() == "Fillet" and p.text.text() == "Click the edges to round"
    assert not p.button.isEnabled() and not w.tool_bar.active
    assert p.go() is False  # (nothing picked yet)
    click(w, TOP)  # not an edge: nothing happens
    assert not w.view.sel_faces and p.asking
    click(w, FRONT_EDGE)
    assert p.button.isEnabled() and p.button.text() == "Continue · edge"
    click(w, RIGHT_EDGE)  # added, without Ctrl
    assert len(w.view.sel_edges) == 2 and p.button.text() == "Continue · 2 edges"
    assert not w.quick.buttons  # (no other tools offered meanwhile)
    click(w, EMPTY)  # beside it: what is picked stays
    assert len(w.view.sel_edges) == 2
    QTest.keyClick(w.view, Qt.Key_Return)
    assert not p.asking and p.isHidden() and w.tool_bar.active
    w.tool_bar.finish()
    assert w.doc.features[-1].kind == "fillet" and len(w.doc.features[-1].edges) == 2 and not w.doc.errors


def test_a_tool_for_one_face_starts_with_the_click(win):
    w = win
    w.view.sel_edges = {0}
    w.hole()
    assert w.picks.asking and not w.view.sel_edges and w.picks.button.isHidden()  # (an edge is no use to it)
    click(w, (52, 11, 10))  # the rod's round side is no place for a hole
    assert w.picks.asking
    click(w, (12, 10, 10))
    assert not w.picks.asking and w.tool_bar.active and w.doc.features[-1].kind == "hole"
    w.tool_bar.finish()
    assert not w.doc.errors
    hole = min((e for e in w.doc.part.edges() if e.geom_type.name == "CIRCLE" and abs(e.arc_center.X - 60) > 1),
               key=lambda e: -e.arc_center.Z)
    assert (hole.arc_center.X, hole.arc_center.Y) == pytest.approx((12, 10), abs=0.5)  # where it was clicked


def test_a_click_picks_a_whole_body_when_bodies_are_asked_for(win):
    w = win
    w.move_bodies()
    click(w, TOP)
    assert w._selected_bodies() == [0] and w.picks.button.text() == "Continue · body 1"
    click(w, ROD_TOP)
    assert w._selected_bodies() == [0, 1]
    click(w, TOP)  # again: dropped
    assert w._selected_bodies() == [1]
    w.picks.button.click()
    assert w.tool_bar.active and len(w.doc.features[-1].ref_sigs) == 1
    w.tool_bar.cancel()
    w.cancel()
    w.combine_bodies()
    click(w, TOP)
    assert w.picks.asking and not w.picks.button.isEnabled()  # one isn't enough
    click(w, ROD_TOP)
    assert w.picks.go() and w.tool_bar.active


def test_what_ends_the_asking(win):
    w = win
    p = w.picks
    w.shell()
    click(w, TOP)
    w.cancel()  # Esc: first the asking, then what is picked
    assert not p.asking and p.isHidden() and w.view.sel_faces
    w.cancel()
    assert not w.view.sel_faces
    w.shell()
    assert w.selector.step_back(500, 350) == "cancel tool" and not p.asking
    w.shell()
    w.thicken()  # another tool asks instead
    assert p.title.text() == "Thicken" and p.asking
    w._sketch_on_plane("Top")
    assert not p.asking and w.mode == "sketch"
    w.finish_sketch()
    w.fillet()
    w.edit_feature(w.features.item(1))  # a step is opened
    assert w.tool_bar.active and not p.asking and p.isHidden()


def test_a_notice_offers_what_to_do_first(win, monkeypatch):
    w = win
    w.doc = Document([])
    w.rebuild()
    w.extrude()
    p = w.picks
    assert not p.asking and not p.isHidden() and "Draw a closed shape" in p.text.text()
    p.button.click()
    assert w.mode == "sketch" and p.isHidden()
    w.sketch.add_line(w.sketch.add_point(0, 0), w.sketch.add_point(10, 0))
    w.extrude_from_sketch()
    assert "no closed shape" in p.text.text() and p.button.text() == "Edit sketch"
    p.button.click()
    assert w.mode == "sketch"
    w.finish_sketch()
    w.fillet()  # nothing to round yet
    assert not p.asking and "no part" in p.text.text()
    p._timer.timeout.emit()
    assert p.isHidden()


def test_only_what_can_be_used_lights_up(win):
    w = win
    q = at(w, TOP)
    w.on_hover(q.x(), q.y())
    assert w.view.hover_face is not None
    w.fillet()
    w.on_hover(q.x(), q.y())
    assert w.view.hover_face is None
    q = at(w, FRONT_EDGE)
    w.on_hover(q.x(), q.y())
    assert w.view.hover_edge is not None
    w.shell()
    w.on_hover(q.x(), q.y())
    assert w.view.hover_edge is None and w.view.hover_face is not None


@pytest.mark.parametrize("tool", ["shell", "thicken", "offset_faces", "tilt_face", "slide_face", "curve_face", "flush_face", "delete_faces",
                                  "thread", "lettering", "pushpull", "fillet", "chamfer", "hole", "pattern", "mirror_step",
                                  "move_bodies", "mirror_bodies", "split_bodies", "combine_bodies", "add_joint", "mate_faces",
                                  "construct_axis", "_sketch_on_selected_face"])
def test_every_tool_asks_and_names_what_to_click(win, tool):
    w = win
    w.features.setCurrentRow(-1)
    getattr(w, tool)()
    assert w.picks.asking and w.picks.text.text().lower().count("click") == 1, tool
    assert w.picks.title.text() and not w.tool_bar.active
    n = len(w.doc.features)
    w.picks.go()  # (nothing picked: nothing started)
    assert w.picks.asking and len(w.doc.features) == n


def test_the_card_fits_a_narrow_view(win):
    w = win
    w.view.resize(420, 500)
    w.construct_axis()
    assert w.picks.width() <= 420 - 24 and w.picks.geometry().bottom() < 500 and w.picks.y() > 0
    w.view.resize(1200, 700)
    w.picks._place()  # (a window not shown gets no resize event)
    assert abs(w.picks.geometry().center().x() - 600) <= 2
