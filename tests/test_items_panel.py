"""The Items panel: bodies, sketches, planes and axes, and folders, each shown or hidden in the view
from a check box without changing the model; one undo step each, saved with the project."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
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
    assert [c.text(0) for c in kids(g["datums"])] == ["Top (XY)", "Front (XZ)", "Right (YZ)", "Mid"]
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
    kids(groups(w)["datums"])[3].setCheckState(0, Qt.Unchecked)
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
    w._item_clicked(kids(groups(w)["datums"])[3])
    assert w._current_step() == 4
    w._item_opened(kids(groups(w)["sketches"])[0])
    assert w.mode == "sketch" and w.sketch_index == 0


def test_each_reference_plane_has_its_own_check_box(w):
    undo, dirty = len(w._undo), w.dirty
    kids(groups(w)["datums"])[1].setCheckState(0, Qt.Unchecked)
    assert w.view.plane_keys() == ["Top", "Right", "#4"]
    g = groups(w)["datums"]
    assert [c.checkState(0) == Qt.Checked for c in kids(g)] == [True, False, True, True]
    assert g.checkState(0) == Qt.PartiallyChecked
    assert len(w._undo) == undo and w.dirty == dirty  # not a change to the project
    w._item_clicked(kids(g)[0])
    assert w.view.sel_plane == "Top"
    w._item_clicked(kids(g)[1])
    assert w.view.sel_plane == "Top"  # (a hidden one can't be)
    g.setCheckState(0, Qt.Unchecked)  # the group: all of them, the construction plane too
    assert w.view.plane_keys() == [] and w.view.sel_plane is None and w.doc.features[4].hidden
    groups(w)["datums"].setCheckState(0, Qt.Checked)
    assert w.view.plane_keys() == ["Top", "Front", "Right", "#4"]


def test_p_brings_back_the_planes_that_were_shown(w):
    w.show_items([("ref", "Front")], False)
    w.view.toggle_planes()
    assert w.view.plane_keys() == ["#4"]
    assert [c.checkState(0) == Qt.Checked for c in kids(groups(w)["datums"])] == [False, False, False, True]
    w.view.toggle_planes()
    assert w.view.plane_keys() == ["Top", "Right", "#4"]
    w.show_items([("ref", "Top"), ("ref", "Right")], False)  # the last ones, one by one
    w.view.toggle_planes()
    assert w.view.plane_keys() == ["Top", "Front", "Right", "#4"]


def test_a_plane_is_hidden_from_its_menu(w):
    for key in ("Right", "#4"):
        w.view.sel_plane = key
        more = w._quick_spec()[3]
        next(slot for label, slot, _ in more if "Hide" in label)()
        assert key not in w.view.plane_keys() and w.view.sel_plane is None
    assert w.view.plane_keys() == ["Top", "Front"]


def test_a_sketch_has_its_own_choice_of_planes(w):
    w.show_items([("ref", "Front")], False)
    w.enter_sketch(0)
    rows = kids(groups(w)["datums"])
    assert [r.checkState(0) == Qt.Checked for r in rows[:3]] == [False] * 3  # as none is shown
    assert "not shown in a sketch" in rows[3].text(0)
    rows[1].setCheckState(0, Qt.Checked)
    assert w.view.plane_keys() == ["Front"]
    assert kids(groups(w)["datums"])[1].checkState(0) == Qt.Checked
    c = w.view.camera.project(np.zeros((1, 3)), w.view.width(), w.view.height())[0]
    assert w.view.pick_plane(*c[:2]) is None  # only to look at
    w.finish_sketch()
    assert w.view.plane_keys() == ["Top", "Right", "#4"]
    assert [r.checkState(0) == Qt.Checked for r in kids(groups(w)["datums"])] == [True, False, True, True]
    w.enter_sketch(0)
    assert w.view.plane_keys() == ["Front"]
    w.view.toggle_planes()  # P
    assert w.view.plane_keys() == [] and "hidden" in w.statusBar().currentMessage()
    w.view.toggle_planes()
    assert w.view.plane_keys() == ["Top", "Front", "Right"]
    assert [r.checkState(0) == Qt.Checked for r in kids(groups(w)["datums"])[:3]] == [True] * 3
    w.finish_sketch()
    assert w.view.plane_keys() == ["Top", "Right", "#4"]


def test_the_planes_shown_are_kept_between_runs(w):
    from rcad.app import MainWindow
    w.show_items([("ref", "Front"), ("ref", "Top")], False)
    w.enter_sketch(0)
    w.show_items([("ref", "Right")], True)
    again = MainWindow().view
    assert again.planes_on == {"Right"} and again.planes_in_sketch == {"Right"}
    w.finish_sketch()
    w.view.toggle_planes()
    again = MainWindow().view
    assert again.planes_on == set()
    again.toggle_planes()
    assert again.planes_on == {"Top", "Front", "Right"}
