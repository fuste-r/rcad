import json
import os
import stat
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import kernel, recovery
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def _doc(width=40.0):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, width, 20)
    return Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=5)])


@pytest.fixture(autouse=True)
def clean_recovery():
    """Each test starts (and ends) with an empty recovery folder."""
    for f in recovery.recovery_dir().glob("*"):
        f.unlink()
    yield
    for f in recovery.recovery_dir().glob("*"):
        f.unlink()


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _orphan(file):
    """Make a recovery copy look like it was left by an rCad that has since crashed."""
    payload = json.loads(file.read_text())
    payload["pid"] = _dead_pid()
    file.write_text(json.dumps(payload))


# -- saving

def test_save_keeps_the_previous_version_as_bak(tmp_path):
    path = str(tmp_path / "p.rcad")
    _doc(40).save(path)
    first = open(path).read()
    _doc(55).save(path)
    assert open(path + ".bak").read() == first
    assert Document.load(path).features[0].sketch.points[1][0] == pytest.approx(55)
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_a_failed_write_leaves_the_old_file_whole(tmp_path, monkeypatch):
    path = str(tmp_path / "p.rcad")
    _doc(40).save(path)
    before = open(path).read()

    def crash(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(kernel.os, "replace", crash)
    with pytest.raises(OSError, match="disk full"):
        _doc(55).save(path)
    assert open(path).read() == before
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []  # no litter


def test_a_document_that_cannot_be_written_touches_nothing(tmp_path, monkeypatch):
    path = str(tmp_path / "p.rcad")
    _doc(40).save(path)
    before = open(path).read()
    doc = _doc(55)
    monkeypatch.setattr(doc, "to_dict", lambda: {"bad": object()})
    with pytest.raises(TypeError):
        doc.save(path)
    assert open(path).read() == before and not os.path.exists(path + ".bak")


def test_save_keeps_file_permissions(tmp_path):
    path = str(tmp_path / "p.rcad")
    _doc().save(path)
    os.chmod(path, 0o640)
    _doc(50).save(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640
    fresh = str(tmp_path / "new.rcad")
    _doc().save(fresh)
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(os.stat(fresh).st_mode) == 0o666 & ~umask


# -- recovery copies

def test_a_running_rcads_copy_is_not_offered():
    saver = recovery.Autosaver()
    saver.write(_doc(), None)
    assert recovery.find_recoveries() == []  # this process is alive
    _orphan(saver.file)
    found = recovery.find_recoveries()
    assert len(found) == 1 and found[0].project is None and found[0].name == "an untitled project"
    assert found[0].document().features[0].sketch.points[1][0] == pytest.approx(40)


def test_copies_their_project_holds_already_and_broken_ones_are_dropped(tmp_path):
    path = str(tmp_path / "p.rcad")
    saver = recovery.Autosaver()
    saver.write(_doc(), path)
    _orphan(saver.file)
    _doc().save(path)  # saved after the copy was taken
    payload = json.loads(saver.file.read_text())
    os.utime(path, (payload["saved_at"] + 5, payload["saved_at"] + 5))
    broken = recovery.recovery_dir() / f"junk{recovery.SUFFIX}"
    broken.write_text("{not json")
    assert recovery.find_recoveries() == []
    assert not saver.file.exists() and not broken.exists()


def test_renaming_the_project_moves_the_copy(tmp_path):
    saver = recovery.Autosaver()
    first = saver.write(_doc(), None)
    second = saver.write(_doc(), str(tmp_path / "named.rcad"))
    assert not first.exists() and second.exists() and second.name.startswith("named-")


# -- the window

def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    return MainWindow()


def test_autosave_only_with_unsaved_changes_and_cleared_by_save(qapp, monkeypatch, tmp_path):
    w = _window(monkeypatch)
    assert w.autosave_timer.isActive() and w.autosave_timer.interval() == 60_000
    assert w.autosave() is False and w.autosaver.file is None  # nothing changed yet
    w.doc = _doc()
    w.mark_dirty()
    assert w.autosave() is True and w.autosaver.file.exists()
    copy = w.autosaver.file
    w.path = str(tmp_path / "p.rcad")
    w.file_save()
    assert not copy.exists() and w.autosaver.file is None and os.path.exists(w.path)
    assert w.autosave() is False


def test_closing_on_purpose_leaves_nothing_to_recover(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.doc = _doc()
    w.mark_dirty()
    w.autosave()
    copy = w.autosaver.file
    w.closeEvent(QCloseEvent())  # "discard unsaved changes?" -> yes
    assert not copy.exists() and not w.autosave_timer.isActive()


def test_restore_after_a_crash(qapp, monkeypatch, tmp_path):
    path = str(tmp_path / "p.rcad")
    _doc(40).save(path)
    crashed = _window(monkeypatch)
    crashed._load(Document.load(path), path)
    crashed.doc.features[0].sketch.points[1][0] = 70  # unsaved work
    crashed.mark_dirty()
    crashed.autosave()
    _orphan(crashed.autosaver.file)  # ... and then rCad died
    crashed.autosaver.file = None

    w = _window(monkeypatch)
    assert w.recovery.offer()
    QTest.mouseClick(w.recovery.notice.restore, Qt.LeftButton)
    assert w.recovery.notice.isHidden()
    assert w.path == os.path.abspath(path) and w.dirty
    assert w.doc.features[0].sketch.points[1][0] == pytest.approx(70)
    assert w.autosaver.file is not None and w.autosaver.file.exists()  # kept until it is saved
    w.file_save()
    assert recovery.find_recoveries() == [] and Document.load(path).features[0].sketch.points[1][0] == 70


def _crashed(width=40.0, project=None):
    """A copy left by an rCad that crashed."""
    saver = recovery.Autosaver()
    saver.write(_doc(width), project)
    _orphan(saver.file)
    return saver.file


def _entries(w):
    w.ribbon.file_menu.aboutToShow.emit()
    return [(a.text(), a.menu()) for a in w.recovery.menu.actions()]


def test_the_notice_stops_nothing_and_fades_when_work_starts(qapp, monkeypatch):
    copy = _crashed()
    w = _window(monkeypatch)
    w.start_fresh()
    assert w.recovery.offer() and not w.recovery.notice.isHidden()
    assert w.mode == "sketch" and w.tool == "line" and not w.dirty
    assert "an untitled project, today" in w.recovery.notice.text.text()
    w.on_click(300, 200, Qt.LeftButton, Qt.NoModifier)
    QTest.qWait(700)
    assert w.recovery.notice.isHidden() and copy.exists()
    again = _window(monkeypatch)
    assert again.recovery.offer()  # there again next time
    QTest.mouseClick(again.recovery.notice.close_button, Qt.LeftButton)
    assert again.recovery.notice.isHidden() and copy.exists()
    later = _window(monkeypatch)
    assert not later.recovery.offer() and len(_entries(later)) == 1  # put away: in the menu only


def test_the_file_menu_lists_every_copy(qapp, monkeypatch, tmp_path):
    w = _window(monkeypatch)
    assert _entries(w) == [] and not w.recovery.menu.isEnabled()
    first, second = _crashed(30), _crashed(50, str(tmp_path / "a&b.rcad"))
    assert w.recovery.offer() and w.recovery.notice.more.text().startswith("1 more")
    (named, sub), (untitled, other) = _entries(w)
    assert named.startswith("a&&b.rcad, today") and untitled.startswith("An untitled project")
    next(a for a in other.actions() if a.text() == "Restore").trigger()
    assert w.doc.features[0].sketch.points[1][0] == pytest.approx(30) and w.dirty and w.path is None
    ((_, sub),) = _entries(w)  # what is open here isn't listed
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    next(a for a in sub.actions() if a.text() == "Delete…").trigger()
    assert second.exists()
    assert not w.recovery.restore(w.recovery.copies()[0]) and w.path is None  # unsaved changes kept
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    next(a for a in sub.actions() if a.text() == "Delete…").trigger()
    assert not second.exists() and _entries(w) == []


def test_working_on_the_project_again_keeps_the_crashed_copy(qapp, monkeypatch, tmp_path):
    path = str(tmp_path / "p.rcad")
    _doc(40).save(path)
    _crashed(70, path)
    w = _window(monkeypatch)
    w._load(Document.load(path), path)
    w.doc.features[0].sketch.points[1][0] = 55
    w.mark_dirty()
    assert w.autosave()
    w.file_save()  # the project is newer than the crashed copy, and different
    (rec,) = w.recovery.copies()
    assert rec.superseded and rec.document().features[0].sketch.points[1][0] == pytest.approx(70)
    assert "(project saved since)" in _entries(w)[0][0]


def test_copies_go_a_month_after_they_were_first_offered():
    copy = _crashed()
    payload = json.loads(copy.read_text())
    payload["saved_at"] -= 90 * 86400  # rCad wasn't started for a season: never offered, so kept
    copy.write_text(json.dumps(payload))
    (rec,) = recovery.find_recoveries()
    rec.mark_offered()
    assert len(recovery.find_recoveries()) == 1
    payload = json.loads(copy.read_text())
    payload["offered_at"] -= (recovery.KEEP_DAYS + 1) * 86400
    copy.write_text(json.dumps(payload))
    assert recovery.find_recoveries() == [] and not copy.exists()


def test_identical_copies_are_offered_once(tmp_path):
    copies = [_crashed(40) for _ in range(5)]
    other, named = _crashed(41), _crashed(40, str(tmp_path / "p.rcad"))
    found = recovery.find_recoveries()
    assert {r.file for r in found} == {copies[-1], other, named}  # the newest of the five
    assert [c.exists() for c in copies] == [False] * 4 + [True]
