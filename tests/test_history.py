import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane

BLOCK = 40 * 30 * 10
PEG = 10 * 10 * 5


def history(fillet_radius=50.0):
    """A block, a fillet on its front top edge (too big at 50), then a separate peg."""
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    sk2 = Sketch(standard_plane("XY"))
    sk2.add_rect(50, 0, 60, 10)
    return Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10),
                     Feature("fillet", value=fillet_radius, edges=[(20.0, 0.0, 10.0)]),
                     Feature("sketch", "S2", sketch=sk2), Feature("extrude", sketch_ref=3, value=5)])


def test_a_failed_step_is_skipped_and_the_rest_still_apply():
    doc = history()
    doc.rebuild(0)
    assert list(doc.errors) == [2] and "too large" in doc.errors[2]
    assert doc.part.volume == pytest.approx(BLOCK + PEG)  # the peg after it is there


def test_the_error_stays_while_later_steps_change_and_goes_when_fixed():
    doc = history()
    doc.rebuild(0)
    doc.features[4].value = 7
    doc.features[4].version += 1
    doc.rebuild()  # only the peg is rebuilt; the fillet comes from the cache, still failed
    assert list(doc.errors) == [2] and doc.part.volume == pytest.approx(BLOCK + 10 * 10 * 7)
    doc.features[2].value = 2
    doc.features[2].version += 1
    doc.rebuild()
    assert doc.errors == {} and doc.part.volume < BLOCK + 10 * 10 * 7  # rounded now


def test_steps_that_needed_a_failed_one_fail_too():
    doc = history(fillet_radius=2.0)
    doc.features[1].profiles = [[100.0, 100.0]]  # the block's extrude finds no region: it fails
    doc.features[1].version += 1
    doc.rebuild(0)
    assert sorted(doc.errors) == [1, 2]  # and the fillet on its edge has nothing to round
    assert doc.part.volume == pytest.approx(PEG)


def test_switching_a_failed_step_off_clears_it():
    doc = history()
    doc.features[2].visible = False
    doc.features[2].version += 1
    doc.rebuild()
    assert doc.errors == {} and doc.part.volume == pytest.approx(BLOCK + PEG)


# -- the panel

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_panel_shows_failed_steps_in_red(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.doc = history()
    w.rebuild()
    item = w.features.item(2)
    assert item.text().startswith("⚠ 2:") and "too large" in item.text()
    assert item.foreground().color().red() > 200
    assert "failed and is skipped" in item.toolTip()
    assert not w.features.item(4).text().startswith("⚠")
    assert w.statusBar().currentMessage().startswith("Step 2 failed and is skipped")
    item.setCheckState(Qt.Unchecked)  # switch it off from the panel
    assert w.doc.errors == {} and not w.features.item(2).text().startswith("⚠")


# -- hover outlines

def test_each_step_outlines_the_faces_it_made():
    doc = history(fillet_radius=2.0)
    doc.rebuild(0)
    m = doc.mesh
    block, fillet, peg = (doc.step_outline(i)[0] for i in (1, 2, 4))
    assert len(block) == 6 and len(peg) == 6 and len(fillet) == 1  # the block's rounded edge is the fillet's
    assert not block & fillet and not block & peg
    (f,) = fillet
    assert m.faces[f].normal is None  # the curved one
    assert len(doc.step_outline(2)[1]) == 4  # its edges
    assert doc.step_outline(0) == doc.step_outline(1)  # a sketch: what was made from it
    assert doc.step_outline(3)[0] == peg


def test_a_cut_outlines_its_pocket_and_a_failed_step_nothing():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    hole = Sketch(standard_plane("XY"))
    hole.add_rect(10, 10, 20, 20)
    doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=10),
                    Feature("sketch", "H", sketch=hole), Feature("extrude", sketch_ref=2, value=10, cut=True)])
    doc.rebuild(0)
    pocket = doc.step_outline(3)[0]
    assert len(pocket) == 4 and all(doc.mesh.faces[f].normal[2] == pytest.approx(0) for f in pocket)  # its walls
    doc = history()  # the fillet fails
    doc.rebuild(0)
    assert doc.step_outline(2) == (set(), set())


def test_hovering_a_step_in_the_panel_outlines_it(qapp, monkeypatch):
    from PySide6.QtCore import QEvent
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.doc = history(fillet_radius=2.0)
    w.rebuild()
    w.features.itemEntered.emit(w.features.item(2))
    assert w.view.step_faces == w.doc.step_outline(2)[0] and len(w.view.step_edges) == 4
    QApplication.sendEvent(w.features.viewport(), QEvent(QEvent.Leave))
    assert w.view.step_faces == set() and w.view.step_edges == set()
