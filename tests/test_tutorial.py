"""The built-in tutorial: each step moves on once it is done, Back/Skip move by hand, ✕ stops."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rcad import tutorial
from rcad.sketch import Constraint


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    return win


def advance(w):
    """The step is done: it shows ✓; the timer would move on, here it is done at once."""
    assert w.check_tutorial(), f"step {w.tutorial_step} ({tutorial.STEPS[w.tutorial_step].title}) not done"
    assert not w.tutorial_card.tick.isHidden()
    w.tutorial_go(w.tutorial_step + 1)


def test_walks_through_a_first_part(w, monkeypatch, tmp_path):
    assert w.start_tutorial()
    assert w.tutorial_running and w.tutorial_step == 0 and w.mode == "sketch"
    assert "step 1 of" in w.tutorial_card.count.text()
    assert not w.check_tutorial()

    sk = w.sketch  # 1: a rectangle
    sk.add_rect(0, 0, 20, 20)
    w.sketcher.solve()
    advance(w)

    assert not w.check_tutorial()  # 2: two sizes
    lines = sk.lines
    sk.constraints.append(Constraint("distance", [lines[0][0], lines[0][1]], value=40))
    sk.constraints.append(Constraint("distance", [lines[1][0], lines[1][1]], value=30))
    w.sketcher.solve()
    advance(w)

    w.finish_sketch()  # 3: leave it
    advance(w)

    assert not w.check_tutorial()  # 4: extrude
    w._extrude_sketch(0)
    assert not w.check_tutorial()  # (still open in the settings bar)
    w.tool_bar.fields["distance"].setText("10")
    w.tool_bar.finish()
    advance(w)

    top = next(i for i, e in enumerate(w.doc.mesh.edges) if abs(e.mid[2] - 10) < 1e-6)  # 5: fillet
    w.view.sel_edges = {top}
    w.fillet()
    w.tool_bar.fields["value"].setText("3")
    w.tool_bar.finish()
    advance(w)

    face = next(i for i, f in enumerate(w.doc.mesh.faces)  # 6: a circle on the top
                if f.normal is not None and f.normal[2] > 0.9 and abs(f.center[2] - 10) < 1e-6)
    w.view.sel_faces = {face}
    w.plane_combo.setCurrentText("Selected face")
    w.new_sketch()
    assert not w.check_tutorial()
    w.sketch.add_circle(w.sketch.add_point(0, 0), 5)
    w.sketcher.solve()
    advance(w)

    i = w.sketch_index  # 7: cut through
    w.finish_sketch()
    w._extrude_sketch(i)
    w.tool_bar.fields["distance"].setText("-10")
    w.tool_bar.finish()
    assert w.doc.features[-1].resolved_cut is True
    advance(w)

    path = str(tmp_path / "first.rcad")  # 8: save
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
    w.file_save()
    advance(w)

    assert w.tutorial_card.title.text() == "Well done"
    w.tutorial_card.next.click()  # Close
    assert not w.tutorial_running and w.tutorial_card.isHidden()


def test_back_skip_and_stop(w):
    w.start_tutorial()
    assert w.tutorial_card.back.isHidden()
    w.tutorial_card.next.click()  # Skip
    assert w.tutorial_step == 1 and w.tutorial_card.next.text() == "Skip ▶"
    w.tutorial_card.back.click()
    assert w.tutorial_step == 0
    w.stop_tutorial()
    assert not w.tutorial_running and w.tutorial_card.isHidden()
    assert not w.check_tutorial()


def test_asks_before_dropping_unsaved_work(w, monkeypatch):
    w.sketch.add_rect(0, 0, 5, 5) if w.mode == "sketch" else None
    w.mark_dirty(True)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    assert not w.start_tutorial() and not w.tutorial_running
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    assert w.start_tutorial() and w.tutorial_running and not w.doc.features[0].sketch.points


def test_every_step_has_text():
    assert len(tutorial.STEPS) == 8
    for s in tutorial.STEPS:
        assert s.title and s.text
