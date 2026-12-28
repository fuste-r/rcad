"""File → Open recent: the projects opened or saved lately."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import recent
from rcad.kernel import Document


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    QSettings("rcad", "rcad").remove("recent_projects")
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    yield MainWindow()
    QSettings("rcad", "rcad").remove("recent_projects")


def _project(folder, name) -> str:
    path = str(folder / name)
    Document().save(path)
    return path


def _entries(w):
    w.ribbon.file_menu.aboutToShow.emit()
    return [a for a in w.recent.menu.actions() if a.toolTip().endswith(".rcad")]


def test_opened_and_saved_projects_are_listed_newest_first(w, tmp_path, monkeypatch):
    assert _entries(w) == [] and not w.recent.menu.isEnabled()
    a, b = _project(tmp_path, "a&b.rcad"), _project(tmp_path, "b.rcad")
    assert w.open_project(a) and w.open_project(b)
    assert recent.recent_projects() == [b, a]
    (only,) = _entries(w)  # not the one open now
    assert only.toolTip() == a and only.text().startswith("&1  a&&b.rcad  (")
    only.trigger()
    assert w.path == a and recent.recent_projects() == [a, b]
    w.path = str(tmp_path / "c.rcad")  # saved under another name
    w.file_save()
    assert [os.path.basename(p) for p in recent.recent_projects()] == ["c.rcad", "a&b.rcad", "b.rcad"]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    w.mark_dirty()
    _entries(w)[0].trigger()
    assert w.path.endswith("c.rcad") and w.dirty  # unsaved changes kept
    w.recent.menu.actions()[-1].trigger()
    assert recent.recent_projects() == [] and _entries(w) == []


def test_missing_and_broken_projects(w, tmp_path):
    gone, broken = _project(tmp_path, "gone.rcad"), tmp_path / "broken.rcad"
    recent.note_project(gone)
    os.unlink(gone)
    (entry,) = _entries(w)
    assert not entry.isEnabled() and entry.text().endswith("not found")
    broken.write_text("{}")
    assert not w.open_project(str(broken)) and recent.recent_projects() == [gone] and w.path is None


def test_the_list_is_short_and_survives_nonsense(w, tmp_path):
    for n in range(14):
        recent.note_project(str(tmp_path / f"{n}.rcad"))
    assert len(recent.recent_projects()) == 10 and recent.recent_projects()[0].endswith("13.rcad")
    QSettings("rcad", "rcad").setValue("recent_projects", "{oops")
    assert recent.recent_projects() == []
    assert recent.folder_label(os.path.expanduser("~/parts/x.rcad")) == os.path.join("~", "parts")
