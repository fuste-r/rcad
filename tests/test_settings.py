"""Settings (File → Settings…, Ctrl+,): the theme, units for new projects, how often unsaved work is
copied for recovery, and the keyboard shortcuts, each changeable and kept between runs."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import settings_dialog, shortcuts


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    yield win
    shortcuts.reset()  # (back to the defaults for the other tests)
    QSettings("rcad", "rcad").remove("menu_keys")
    QSettings("rcad", "rcad").remove("new_units")
    QSettings("rcad", "rcad").remove("autosave_minutes")


def row_of(dlg, what):
    return next(r for r in range(dlg.table.rowCount()) if dlg.table.item(r, 1).text() == what)


def test_changing_a_single_key(w):
    dlg = w.open_settings()
    assert dlg.isVisible() and dlg.tabs.count() == 2
    r = row_of(dlg, "Extrude the selected (or last) sketch")
    assert dlg.table.item(r, 2).text() == "E"
    dlg.table.item(r, 2).setText("k")  # (as typed in the cell)
    assert dlg.note.text() == "Changed." and shortcuts.lookup("model", "K") == "extrude"
    assert shortcuts.lookup("model", "E") is None and "<b>K</b></td><td>Extrude" in shortcuts.sheet_html("model")
    # a key in use is refused, and says what has it
    r = row_of(dlg, "Extrude the selected (or last) sketch")
    dlg.table.item(r, 2).setText("F")
    assert "F already does: Fillet" in dlg.note.text() and dlg.table.item(r, 2).text() == "K"
    assert shortcuts.set_key("model", "extrude", "Ctrl+E") == "A shortcut is a letter, Shift and a letter, or Delete."
    assert shortcuts.set_key("sketch", "tool:line", "Q").startswith("Q already does: Construction")  # (fixed ones too)
    # kept between runs
    shortcuts._overrides.clear()
    shortcuts.load()
    assert shortcuts.lookup("model", "K") == "extrude"
    # and the key works in the view
    called = []
    w.extrude = lambda: called.append(1)
    QTest.keyClick(w.view, Qt.Key_K)
    assert called == [1]
    dlg.reset_keys()
    assert shortcuts.lookup("model", "E") == "extrude" and shortcuts.lookup("model", "K") is None


def test_changing_a_window_shortcut(w):
    dlg = w.open_settings()
    save = w.key_actions["Save"][0]
    assert save.shortcut().toString() == "Ctrl+S" and "Settings" in w.key_actions
    r = row_of(dlg, "Save")
    dlg.table.item(r, 2).setText("Ctrl+Alt+S")
    assert save.shortcut().toString() == "Ctrl+Alt+S" and settings_dialog.menu_keys() == {"Save": "Ctrl+Alt+S"}
    assert dlg.set_key(("menu", "Open"), "Ctrl+Z") == "Ctrl+Z already does: Undo"
    assert dlg.set_key(("menu", "Open"), "K").startswith("A window shortcut needs Ctrl")
    from rcad.app import MainWindow
    again = MainWindow()  # (a new window has the changed key too)
    assert again.key_actions["Save"][0].shortcut().toString() == "Ctrl+Alt+S"
    dlg.reset_keys()
    assert save.shortcut().toString() == "Ctrl+S"


def test_the_general_settings(w):
    dlg = w.open_settings()
    dlg.autosave.setValue(5)
    assert w.autosave_timer.interval() == 5 * 60_000 and settings_dialog.autosave_minutes() == 5
    dlg.units.setCurrentIndex(dlg.units.findData("in"))
    assert settings_dialog.new_units() == "in"
    w.file_new()
    assert w.doc.units == "in"
    dlg.theme.setCurrentText("Dark")
    assert w.view.theme.name == "dark"
    dlg.theme.setCurrentText("Light")
