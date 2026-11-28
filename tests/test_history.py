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


# -- order and names

def test_moving_a_step_keeps_its_sketch_references_right():
    doc = history(fillet_radius=2.0)
    doc.rebuild(0)
    volume = doc.part.volume
    doc.move(3, 0)  # the peg's sketch to the top
    assert [f.kind for f in doc.features] == ["sketch", "sketch", "extrude", "fillet", "extrude"]
    assert doc.features[2].sketch_ref == 1 and doc.features[4].sketch_ref == 0
    doc.rebuild()
    assert doc.errors == {} and doc.part.volume == pytest.approx(volume)


def test_a_step_cannot_go_above_its_sketch_nor_a_sketch_below_its_step():
    doc = history()
    assert "has to stay after" in doc.move_check(1, 0)
    assert "has to stay after" in doc.move_check(3, 4)
    with pytest.raises(ValueError):
        doc.move(4, 2)
    assert doc.move_check(4, 3) is not None and doc.move_check(2, 4) is None


def test_deleting_a_sketch_takes_the_steps_built_on_it_and_renumbers_the_rest():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 10, 10)
    sk2 = Sketch(standard_plane("XY"))
    sk2.add_rect(20, 0, 30, 10)
    doc = Document([Feature("sketch", "A", sketch=sk), Feature("revolve", sketch_ref=0, value=90),
                    Feature("sketch", "B", sketch=sk2), Feature("revolve", sketch_ref=2, value=90)])
    doc.delete(0)
    assert [f.name or f.kind for f in doc.features] == ["B", "revolve"] and doc.features[1].sketch_ref == 0


def _panel(qapp, monkeypatch, **kw):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.show()
    w.doc = history(**kw)
    w.rebuild()
    return w


def test_dragging_a_step_in_the_panel_reorders_the_history(qapp, monkeypatch):
    w = _panel(qapp, monkeypatch, fillet_radius=2.0)
    peg = w.doc.features[3]
    w.features.model().moveRow(w.features.model().index(0, 0).parent(), 3, w.features.model().index(0, 0).parent(), 0)
    assert w.doc.features[0] is peg and w.features.item(0).text().startswith("0: S2")
    w.undo()
    assert w.doc.features[3].name == "S2"


def test_a_move_that_would_break_a_step_is_refused(qapp, monkeypatch):
    w = _panel(qapp, monkeypatch, fillet_radius=2.0)
    n = len(w._undo)
    assert not w.move_feature(4, 1)  # above its sketch
    assert "has to stay after" in w.statusBar().currentMessage()
    assert not w.move_feature(2, 0)  # the fillet before the block: no edge to round
    assert w.statusBar().currentMessage().startswith("Can't move it there: fillet would fail")
    assert [f.kind for f in w.doc.features] == ["sketch", "extrude", "fillet", "sketch", "extrude"]
    assert w.doc.errors == {} and len(w._undo) == n and w.features.item(2).text().startswith("2: Fillet")
    w.features.setCurrentRow(2)
    w.move_feature_by(1)  # down, past the peg's sketch: fine
    assert w.doc.features[3].kind == "fillet" and w.doc.errors == {}


def test_renaming_a_step_in_the_panel(qapp, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit
    w = _panel(qapp, monkeypatch)
    w.rename_feature(1)
    editor = w.features.findChild(QLineEdit)
    assert editor is not None and editor.text() == "Extrude"
    editor.setText("Base block")
    QTest.keyClick(editor, Qt.Key_Return)
    QApplication.processEvents()  # the item view closes its editor in a queued call
    assert w.doc.features[1].name == "Base block" and w.doc.features[1].visible
    assert w.features.item(1).text().startswith("1: Base block — Extrude")
    w.undo()
    assert w.doc.features[1].name == ""
