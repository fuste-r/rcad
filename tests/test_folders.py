"""History folders: steps grouped under a name, folded, switched off and moved together."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane

from test_history import BLOCK, PEG, _drag, history


def doc(**kw):
    d = history(fillet_radius=2.0, **kw)
    d.rebuild(0)
    return d


def folders(d):
    return [(d.folders[f.folder]["name"] if f.folder else "") for f in d.features]


# -- in the document

def test_grouping_and_saving():
    d = doc()
    fid = d.group([3, 4], "Peg")
    assert folders(d) == ["", "", "", "Peg", "Peg"] and d.folder_steps(fid) == [3, 4]
    with pytest.raises(ValueError, match="next to each other"):
        d.group([0, 2])
    d.folders[fid]["open"] = False
    again = Document.from_dict(d.to_dict())
    assert folders(again) == folders(d) and again.folders == d.folders and not again.errors
    old = d.to_dict()
    del old["folders"]  # a file from before folders (or a folder it names gone): no folders
    assert folders(Document.from_dict(old, rebuild=False)) == [""] * 5
    assert "folders" not in history().to_dict() and "folder" not in history().features[0].to_dict()


def test_steps_moving_in_and_out_of_folders():
    d = doc()
    d.group([0, 1, 2], "Block")
    d.move(3, 1)  # the peg's sketch, dropped inside the block's folder: it joins it
    assert folders(d) == ["Block"] * 4 + [""]
    d.move(3, 4)  # the fillet, to the end past the peg: out of the folder
    assert folders(d) == ["Block"] * 3 + ["", ""]
    d.move(2, 1)  # moved within its folder: still in it
    assert folders(d) == ["Block"] * 3 + ["", ""]
    d.rebuild(0)
    assert d.errors == {} and d.part.volume < BLOCK + PEG

def test_moving_a_whole_folder_and_keeping_folders_whole():
    d = doc()
    peg = d.group([3, 4], "Peg")
    d.move_folder(peg, 0)
    assert [f.name or f.kind for f in d.features] == ["S2", "extrude", "S", "extrude", "fillet"]
    assert d.features[1].sketch_ref == 0 and d.features[3].sketch_ref == 2
    d.rebuild(0)
    assert not d.errors and d.part.volume < BLOCK + PEG
    with pytest.raises(ValueError, match="has to stay after"):
        d.move_folder(d.group([3, 4], "Block"), 0)  # the block's extrude before its sketch
    d.ungroup(peg)
    assert folders(d) == ["", "", "", "Block", "Block"] and peg not in d.folders
    # a step added at the rollback bar, inside a folder, joins it
    d.set_rollback(4)
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 40, 10, 50)
    assert d.add(Feature("sketch", "S3", sketch=sk)) == 4
    assert folders(d) == ["", "", "", "Block", "Block", "Block"]
    for k in (5, 4, 3):
        d.delete(k)
    assert d.folders == {}  # its steps all gone: the folder goes too

# -- in the panel

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    win = MainWindow()
    win.show()
    win.doc = doc()
    win.rebuild()
    return win


def texts(w):
    return [w.features.item(r).text() for r in range(w.features.count())]


def select(w, *rows):
    w.features.clearSelection()
    for r in rows:
        w.features.item(r).setSelected(True)
    w.features.setCurrentRow(rows[0], w.features.selectionModel().SelectionFlag.Select)


def test_group_rename_fold_and_undo(w):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit
    select(w, 3, 4)
    next(a for a in w.step_actions if a.text() == "Group into folder").trigger()
    editor = w.features.findChild(QLineEdit)  # naming it straight away
    assert editor is not None and editor.text() == "Folder 1"
    editor.setText("Peg")
    QTest.keyClick(editor, Qt.Key_Return)
    QApplication.processEvents()
    assert texts(w)[3] == "▾ 📁 Peg (2)" and texts(w)[4].startswith("    3: S2")
    assert w._row_of(4) == 5 and w._step_of(w.features.item(5)) == 4
    w.edit_feature(w.features.item(3))  # double-click: folded
    assert texts(w)[3] == "▸ 📁 Peg (2)" and w.features.item(4).isHidden() and w.features.item(5).isHidden()
    assert not w.features.item(6).isHidden()  # the rollback bar
    w.undo()  # the rename
    assert w.doc.folders and next(iter(w.doc.folders.values()))["name"] == "Folder 1"
    w.undo()  # the grouping
    assert w.doc.folders == {} and texts(w)[3].startswith("3: S2")
    select(w, 0, 3)
    w.group_steps()
    assert w.doc.folders == {} and "next to each other" in w.statusBar().currentMessage()


def test_switching_a_folder_off_and_seeing_failures(w):
    fid = w.group_steps([3, 4], "Peg")
    item = w.features.item(w._folder_row(fid))
    item.setCheckState(Qt.Unchecked)
    assert not any(w.doc.features[k].visible for k in (3, 4))
    assert w.doc.part.volume < BLOCK and w.doc.part.volume == pytest.approx(w.doc._shapes[2].volume)
    item = w.features.item(w._folder_row(fid))
    assert item.checkState() == Qt.Unchecked
    item.setCheckState(Qt.Checked)
    assert w.doc.part.volume > BLOCK
    w.doc.features[4].value, w.doc.features[4].version = 5.0, 9
    w.doc.features[4].profiles = [[100.0, 100.0]]  # fails
    w.rebuild()
    assert texts(w)[w._folder_row(fid)].startswith("⚠ ▾ 📁 Peg (2)  — 1 failed")


def test_moving_folders_by_keys_and_drags(w):
    block = w.group_steps([0, 1, 2], "Block")
    peg = w.group_steps([3, 4], "Peg")
    w.features.setCurrentRow(w._folder_row(peg))
    w.move_feature_by(-1)  # up past the whole Block folder at once
    assert folders(w.doc) == ["Peg", "Peg", "Block", "Block", "Block"] and not w.doc.errors
    assert w._current_step() is None and w._folder_of(w.features.currentItem()) == peg
    w.undo()
    assert folders(w.doc) == ["Block"] * 3 + ["Peg"] * 2
    _drag(w, w._folder_row(peg), 0)  # drag the Peg folder's row to the top: its steps go with it
    assert folders(w.doc) == ["Peg", "Peg", "Block", "Block", "Block"]
    assert w.doc.features[0].name == "S2" and texts(w)[0] == "▾ 📁 Peg (2)"
    w.undo()
    _drag(w, w._row_of(3), w._row_of(1))  # the peg's sketch dropped inside Block: it joins it
    assert folders(w.doc) == ["Block"] * 4 + ["Peg"] and w.doc.features[1].name == "S2"
    w.undo()
    w.features.setCurrentRow(w._folder_row(block))
    w.move_feature_by(1)  # the block's fillet can follow the peg, but not its sketch
    assert folders(w.doc) == ["Peg", "Peg", "Block", "Block", "Block"] and not w.doc.errors


def test_deleting_a_folder_deletes_its_steps(w):
    fid = w.group_steps([3, 4], "Peg")
    w.features.setCurrentRow(w._folder_row(fid))
    w.delete_feature()
    assert len(w.doc.features) == 3 and w.doc.folders == {}
    w.undo()
    assert len(w.doc.features) == 5 and list(w.doc.folders.values())[0]["name"] == "Peg"


def test_the_folder_menu(w, monkeypatch):
    from PySide6.QtWidgets import QMenu
    from rcad import history_panel
    fid = w.group_steps([3, 4], "Peg")
    shown = []

    class Menu(QMenu):
        def exec(self, *a):
            shown.append([a.text() for a in self.actions()])
    monkeypatch.setattr(history_panel, "QMenu", Menu)
    w._step_menu(w.features.visualItemRect(w.features.item(w._folder_row(fid))).center())
    assert shown[-1] == ["Rename", "Fold", "Move up", "Move down", "Ungroup", "Delete"]
    w._step_menu(w.features.visualItemRect(w.features.item(w._row_of(4))).center())
    assert "Ungroup" in shown[-1] and "Group into folder" in shown[-1]
    w._step_menu(w.features.visualItemRect(w.features.item(w._row_of(1))).center())
    assert "Ungroup" not in shown[-1]
