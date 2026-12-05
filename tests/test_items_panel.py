"""The Items panel: bodies, sketches, planes and axes, and folders, each shown or hidden in the view
from a check box without changing the model; one undo step each, saved with the project."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def two_blocks():
    a = Sketch(standard_plane("XY"))
    a.add_rect(0, 0, 10, 10)
    b = Sketch(standard_plane("XY"))
    b.add_rect(20, 0, 30, 10)
    from rcad.construction import new_plane
    datum = new_plane("offset", "XY")
    datum["dist"] = 5.0
    plane = Feature("plane", "Mid", datum=datum)
    return Document([Feature("sketch", "A", sketch=a), Feature("extrude", sketch_ref=0, value=5),
                     Feature("sketch", "B", sketch=b), Feature("extrude", sketch_ref=2, value=8, new_body=True),
                     plane])


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.doc = two_blocks()
    win.rebuild()
    win.refresh()
    return win


def groups(w):
    QApplication.processEvents()  # (the panel fills again after its own check box's signal)
    t = w.items_tree
    return {t.topLevelItem(k).data(0, Qt.UserRole)[1]: t.topLevelItem(k) for k in range(t.topLevelItemCount())}


def kids(group):
    return [group.child(k) for k in range(group.childCount())]


def test_lists_what_the_model_is_made_of(w):
    g = groups(w)
    assert list(g) == ["bodies", "sketches", "datums", "folders"]
    assert [c.text(0) for c in kids(g["bodies"])] == ["Body 1  (10 × 10 × 5 mm)", "Body 2  (10 × 10 × 8 mm)"]
    assert [c.text(0) for c in kids(g["sketches"])] == ["A", "B"]
    assert [c.text(0) for c in kids(g["datums"])] == ["Mid"]
    assert all(c.checkState(0) == Qt.Checked for grp in g.values() for c in kids(grp) if c.flags() & Qt.ItemIsUserCheckable)
    assert w.history_dock.windowTitle() == "History" and w.items_dock.windowTitle() == "Items"


def test_hiding_a_body_keeps_the_model_and_is_saved(w, tmp_path):
    volume = w.doc.part.volume
    body2 = kids(groups(w)["bodies"])[1]
    body2.setCheckState(0, Qt.Unchecked)  # (the panel's own signal)
    assert w.view.hidden_bodies == {1} and w.doc.part.volume == pytest.approx(volume)
    assert kids(groups(w)["bodies"])[1].checkState(0) == Qt.Unchecked
    assert groups(w)["bodies"].checkState(0) == Qt.PartiallyChecked
    path = str(tmp_path / "h.rcad")
    w.doc.save(path)
    again = Document.load(path)
    assert again.body_looks()[1]["hidden"] is True
    w.undo()
    assert w.view.hidden_bodies == set()
    w.redo()
    assert w.view.hidden_bodies == {1}
    groups(w)["bodies"].setCheckState(0, Qt.Checked)  # the group shows them all
    assert w.view.hidden_bodies == set() and 1 not in w.doc.body_looks()


def test_hiding_sketches_and_planes_only_changes_the_view(w):
    sketch_b = kids(groups(w)["sketches"])[1]
    sketch_b.setCheckState(0, Qt.Unchecked)
    assert w.doc.features[2].visible is False and not w.doc.errors  # (a sketch only hides its curves)
    assert w.doc.features[2].sketch not in w.view.overlay_sketches
    assert "#4" in w.view.construction_planes
    kids(groups(w)["datums"])[0].setCheckState(0, Qt.Unchecked)
    f = w.doc.features[4]
    assert f.hidden and f.visible and "#4" not in w.view.construction_planes
    assert Document.from_dict(w.doc.to_dict()).features[4].hidden
    w.undo()
    assert not w.doc.features[4].hidden


def test_folders_hold_their_steps(w):
    w.doc.group([2, 3, 4], "Second")
    w.refresh()
    (folder,) = kids(groups(w)["folders"])
    assert folder.text(0) == "Second" and [c.text(0).split(":")[0] for c in kids(folder)] == ["2", "3", "4"]
    assert folder.checkState(0) == Qt.Checked
    folder.setCheckState(0, Qt.Unchecked)  # hides the sketch and the plane in it (an extrude has nothing to hide)
    assert w.doc.features[2].visible is False and w.doc.features[4].hidden and w.doc.features[3].visible
    assert kids(groups(w)["folders"])[0].checkState(0) == Qt.Unchecked


def test_clicking_selects_and_double_clicking_edits(w):
    body1 = kids(groups(w)["bodies"])[0]
    w._item_clicked(body1)
    m = w.doc.mesh
    assert w.view.sel_faces and {m.face_body[f] for f in w.view.sel_faces} == {0}
    w._item_clicked(kids(groups(w)["datums"])[0])
    assert w._current_step() == 4
    w._item_opened(kids(groups(w)["sketches"])[0])
    assert w.mode == "sketch" and w.sketch_index == 0
