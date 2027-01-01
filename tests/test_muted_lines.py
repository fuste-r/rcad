"""Lines of the model that aren't drawn: picked ones, and those between faces that are nearly flat."""
import math

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from rcad import display, muted_lines
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane


def sketch(z=0.0, *rects):
    sk = Sketch(SketchPlane((0, 0, z), (1, 0, 0), (0, 0, 1)))
    for r in rects:
        sk.add_rect(*r)
    return sk


def block(*more) -> Document:
    doc = Document([Feature("sketch", "A", sketch=sketch(0.0, (0, 0, 40, 20))), Feature("extrude", sketch_ref=0, value=10.0), *more])
    doc.rebuild()
    return doc


def prism(sides):
    """A many-sided rod, as a mesh would draw a round one."""
    sk = Sketch(SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)))
    ids = [sk.add_point(10 * math.cos(2 * math.pi * k / sides), 10 * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    for a, b in zip(ids, ids[1:] + ids[:1]):
        sk.add_line(a, b)
    doc = Document([Feature("sketch", "R", sketch=sk), Feature("extrude", sketch_ref=0, value=10.0)])
    doc.rebuild()
    return doc


def at(doc, *p):
    """The edge whose middle is at p."""
    return int(np.argmin([np.linalg.norm(np.asarray(e.mid) - p) for e in doc.mesh.edges]))


FRONT_TOP, LEFT_TOP = (20, 0, 10), (0, 10, 10)


# -- flat lines
def test_a_block_has_no_flat_lines():
    assert muted_lines.flat_edges(block().mesh) == set()


@pytest.mark.parametrize("sides, muted", [(48, 48), (40, 40), (24, 0)])  # 7.5, 9 and 15 degrees a side
def test_the_sides_of_a_many_sided_rod(sides, muted):
    doc = prism(sides)
    flat = muted_lines.flat_edges(doc.mesh)
    assert len(flat) == muted
    assert all(abs(doc.mesh.edges[i].mid[2] - 5.0) < 1e-6 for i in flat)  # (not the outlines of its ends)


def test_where_a_fillet_runs_into_the_faces():
    doc = block(Feature("fillet", value=3.0, edges=[FRONT_TOP]))
    assert not doc.errors
    flat = muted_lines.flat_edges(doc.mesh)
    assert flat == {at(doc, 20, 3, 10), at(doc, 20, 0, 7)}


def test_the_seam_of_a_round_hole():
    sk = sketch()
    sk.add_circle(sk.add_point(20, 10), 4)
    doc = block(Feature("sketch", "H", sketch=sk), Feature("extrude", sketch_ref=2, value=10.0, cut=True))
    flat = muted_lines.flat_edges(doc.mesh)
    assert len(flat) == 1 and doc.mesh.edge_seam[next(iter(flat))]


# -- picked lines
def test_muted_lines_are_kept_in_the_file():
    doc = block()
    assert "muted_lines" not in doc.to_dict()
    doc.mute_edges({at(doc, *FRONT_TOP)})
    again = Document.from_dict(doc.to_dict())
    assert again.muted_edges() == {at(again, *FRONT_TOP)}
    again.mute_edges(again.muted_edges(), False)
    assert again.muted_edges() == set() and "muted_lines" not in again.to_dict()


def test_they_follow_the_model():
    doc = block()
    doc.mute_edges({at(doc, *FRONT_TOP)})
    doc.features[1].value = 15.0
    doc.rebuild(0)
    assert doc.muted_edges() == {at(doc, 20, 0, 15)}


def test_a_line_cut_in_two_stays_muted_and_comes_back_whole():
    doc = block()
    doc.mute_edges({at(doc, *FRONT_TOP)})
    doc.features += [Feature("sketch", "N", sketch=sketch(10.0, (15, -1, 25, 5))),
                     Feature("extrude", sketch_ref=2, value=4.0, cut=True, flip=True)]
    doc.rebuild()
    left, right = at(doc, 7.5, 0, 10), at(doc, 32.5, 0, 10)
    assert doc.muted_edges() == {left, right}
    doc.mute_edges({left}, False)  # one piece of it
    assert doc.muted_edges() == {right}
    doc.mute_edges({left})
    doc.features[3].visible = False
    doc.rebuild(0)
    assert doc.muted_edges()


def test_many_at_once():
    doc = prism(48)
    doc.mute_edges(range(len(doc.mesh.edges)))
    assert len(doc.muted_edges()) == len(doc.mesh.edges) == 144
    again = Document.from_dict(doc.to_dict())
    again.features[1].value = 12.0  # (and those follow too)
    again.rebuild(0)
    assert len(again.muted_edges()) == 144


def test_one_that_is_gone_waits():
    doc = block()
    doc.mute_edges({at(doc, *FRONT_TOP), at(doc, *LEFT_TOP)})
    doc.features[1].visible = False
    doc.rebuild(0)
    assert doc.muted_edges() == set()
    doc.features[1].visible = True
    doc.rebuild(0)
    assert doc.muted_edges() == {at(doc, *FRONT_TOP), at(doc, *LEFT_TOP)}


def test_a_broken_file_is_no_trouble():
    d = block().to_dict()
    for bad in ("x", [1, {}, {"mid": [0, 0, 0]}], None):
        assert Document.from_dict({**d, "muted_lines": bad}).muted_edges() == set()


# -- the window
@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow()
    w.view.resize(1000, 700)
    w.doc = block()
    w.rebuild()
    yield w
    w.set_display(mute_flat=False)


def tools(w):
    return {label: slot for label, slot, _tip in w._quick_spec()[3]}


def test_mute_show_and_undo(win):
    w = win
    e = at(w.doc, *FRONT_TOP)
    w.view.sel_edges = {e}
    tools(w)["Mute lines"]()
    assert w.view.quiet_edges() == {e} and not w.view.sel_edges and w.dirty
    w.undo()
    assert w.view.quiet_edges() == set()
    w.redo()
    assert w.view.quiet_edges() == {e}
    w.view.sel_edges = {e}  # it can still be picked
    assert "Mute lines" not in tools(w)
    tools(w)["Show lines"]()
    assert w.view.quiet_edges() == set()


def test_a_muted_line_can_still_be_filleted(win):
    w = win
    e = at(w.doc, *FRONT_TOP)
    w.view.sel_edges = {e}
    w.mute_lines()
    w.view.sel_edges = {e}
    w.fillet()
    assert w.tool_bar.active and not w.doc.errors
    w.tool_bar.cancel()


def test_flat_lines_switch_is_remembered_and_show_all_ends_both(win):
    w = win
    w.doc = prism(48)
    w.rebuild()
    before = len(w._undo)
    w.flat_lines_action.trigger()
    assert len(w.view.quiet_edges()) == 48 and display.load()[2] and len(w._undo) == before
    top = next(i for i, e in enumerate(w.doc.mesh.edges) if abs(e.mid[2] - 10) < 1e-6)
    w.view.sel_edges = {top}
    w.mute_lines()
    assert len(w.view.quiet_edges()) == 49
    w.show_lines_action.trigger()
    assert w.view.quiet_edges() == set() and not w.flat_lines_action.isChecked() and not display.load()[2]
    w.show_lines_action.trigger()
    assert "No lines are muted" in w.statusBar().currentMessage()
