import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import construction, patterns, refs
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

from test_holes import drill, plate

PLATE = 40 * 30 * 10


def ends(line):
    return sorted(tuple(np.round(p, 6)) for p in (line[0], line[-1]))


def filleted():
    doc = plate()
    doc.features.append(Feature("fillet", value=2.0, edges=[(20.0, 0.0, 10.0)]))
    doc.rebuild(0)
    return doc


def on_a_plane():
    """The plate, a plane 10 above XY (step 2), a 5 x 5 sketch on it (3) and its extrusion (4)."""
    doc = plate()
    doc.features.append(Feature("plane", "P", datum=construction.new_plane("offset", "XY")))
    s = Sketch(standard_plane("XY"))
    s.add_rect(0, 0, 5, 5)
    doc.features += [Feature("sketch", "On P", sketch=s, datum_ref=2), Feature("extrude", sketch_ref=3, value=5)]
    doc.rebuild(0)
    return doc


# -- what a step was picked on

def test_a_fillet_shows_the_edge_it_rounded_though_it_is_gone():
    doc = filleted()
    lines = doc.step_inputs(2)["lines"]
    assert [ends(l) for l in lines] == [[(0, 0, 10), (40, 0, 10)]]
    assert not any(np.allclose(sorted(ends(refs.edge_path(e))), ends(lines[0])) for e in doc.part.edges())


def test_a_hole_shows_its_face_and_a_move_its_body():
    doc = plate()
    drill(doc)
    lines = doc.step_inputs(2)["lines"]
    assert len(lines) == 4 and all(np.allclose(np.asarray(l)[:, 2], 10) for l in lines)  # the top face
    body = refs.body_signature(doc.part.solids()[0])
    doc.features.append(Feature("move", offset=(0, 0, 20), ref_sigs=[body]))
    doc.rebuild()
    assert len(doc.step_inputs(3)["lines"]) == 12 + 2  # the block's edges and the hole's rims (not its seam)
    assert doc.step_inputs(0) == {"lines": [], "points": []}  # a sketch is picked on nothing
    doc.set_rollback(2)
    assert doc.step_inputs(2) == {"lines": [], "points": []}  # rolled back


# -- switching a step off

def test_steps_built_from_a_switched_off_step_fail_and_say_why():
    doc = on_a_plane()
    assert doc.errors == {} and doc.part.volume == pytest.approx(PLATE + 125)
    doc.features[2].visible = False
    doc.features[2].version += 1
    doc.rebuild()
    assert doc.errors == {3: "it is built from step 2 (P), which is switched off",
                          4: "its sketch, step 3 (On P), failed"}
    assert doc.part.volume == pytest.approx(PLATE)
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    apply_result(again, Builder().rebuild(again.to_dict()))  # the worker says the same
    assert again.errors == doc.errors
    doc.features[2].visible = True
    doc.features[2].version += 1
    doc.rebuild()
    assert doc.errors == {}


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    return w


def load(w, doc):
    w.doc = doc
    w.rebuild()
    w.refresh()
    return w


def test_hovering_a_step_shows_what_it_is_built_from(win):
    w = load(win, on_a_plane())
    w.show_step(4)  # the extrusion: its sketch
    assert w.view.step_uses["sketches"] == [w.doc.features[3].sketch] and w.view.step_faces
    w.show_step(3)  # the sketch: the plane it is on (a closed square)
    (loop,) = w.view.step_uses["lines"]
    assert len(loop) == 5 and np.allclose(loop[0], loop[-1]) and np.allclose(np.asarray(loop)[:, 2], 10)
    w.show_step(None)
    assert w.view.step_uses == {} and not w.view.step_faces


def test_hovering_a_fillet_or_a_pattern(win):
    doc = filleted()
    drill(doc, at=(10.0, 15.0, 10.0))
    p = patterns.new_pattern("linear")
    doc.features.append(Feature("pattern", section_refs=[3], pattern=p))
    w = load(win, doc)
    assert w.doc.errors == {}
    w.show_step(2)
    assert [ends(l) for l in w.view.step_uses["lines"]] == [[(0, 0, 10), (40, 0, 10)]]
    w.show_step(4)  # the pattern: the hole it repeats
    assert w.view.step_uses["lines"] and not w.view.step_uses["sketches"]


def test_a_switched_off_step_is_marked_in_the_list(win):
    w = load(win, on_a_plane())
    item = w.features.item(2)
    item.setCheckState(item.checkState().__class__.Unchecked)  # switch the plane off
    assert w.features.item(2).text().endswith("(off)") and "Switched off" in w.features.item(2).toolTip()
    assert "switched off" in w.features.item(3).text() and w.features.item(3).text().startswith("⚠")
    assert "Step 3 failed" in w.statusBar().currentMessage()
    w.undo()
    assert w.doc.errors == {} and not w.features.item(2).text().endswith("(off)")
