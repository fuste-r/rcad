"""rCad's windows look alike: drawn icons, one blue button at most, and all they hold to be seen."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QPushButton

from rcad import app as appmod
from rcad import windows
from rcad.about import show_about
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane


@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow()
    sk = Sketch(SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(0, 0, 40, 20)
    w.doc = Document([Feature("sketch", "A", sketch=sk), Feature("extrude", sketch_ref=0, value=10.0)], variables={"wall": 3.0})
    w.rebuild()
    return w


OPEN = {"settings": lambda w: w.open_settings(), "variables": lambda w: appmod.VariablesDialog(w, w.doc.variables),
        "materials": lambda w: w.materials_tool.show(), "variants": lambda w: w.variants_tool.show(),
        "mass": lambda w: w.mass_tool.show(), "about": show_about, "bug": lambda w: w.bugs.open(),
        "console": lambda w: w.console.show(), "script": lambda w: w.script_tool.open(),
        "library": lambda w: w.library_tool.open(), "tutorials": lambda w: w.open_tutorials(), "drawing": lambda w: w.open_drawing()}
BLUE = {"variables": "OK", "bug": "Open on GitHub", "script": "OK", "library": "Insert", "tutorials": "Start", "drawing": "Save…"}


@pytest.mark.parametrize("name", list(OPEN))
def test_every_window_is_dressed(win, name):
    d = OPEN[name](win)
    d.show()
    QApplication.processEvents()
    assert d.layout().contentsMargins().left() == windows.EDGE
    buttons = d.findChildren(QPushButton)
    for b in buttons:
        assert not b.text() or b.text()[0].isascii(), b.text()
        assert b.text() or (not b.icon().isNull() and b.toolTip()), "a button that says nothing"
        assert not isinstance(b.parentWidget(), QDialogButtonBox) or b.icon().isNull()
    assert [b.text().replace("&", "") for b in buttons if b.isDefault()] == ([BLUE[name]] if name in BLUE else [])
    d.close()


def test_the_marks_are_drawn_for_both_themes(win):
    for dark in (False, True):
        css = windows.sheet(dark)
        assert css.count('url("') == 7 and 'url("")' not in css


def test_icons_follow_the_theme(win):
    d = win.variants_tool.show()
    b = next(b for b in d.findChildren(QPushButton) if b.text() == "Remove")

    def ink():
        img = b.icon().pixmap(32, 32).toImage()
        return max((img.pixelColor(x, y).lightness() for x in range(img.width()) for y in range(img.height())
                    if img.pixelColor(x, y).alpha() > 250), default=0)
    win.set_theme("light", save=False)
    light = ink()
    win.set_theme("dark", save=False)
    assert ink() > light + 40


def test_variables_show_and_change_their_values(win):
    d = appmod.VariablesDialog(win, {"wall": 3.0, "depth": 14.0})
    assert [d.table.item(0, c).text() for c in (0, 1)] == ["wall", "3"]
    d.table.item(0, 1).setText("depth / 4")
    assert d.variables()["wall"] == 3.5 and d.table.item(0, 1).text() == "3.5"
    d.table.item(0, 1).setText("nonsense")
    assert d.variables()["wall"] == 3.5 and not d.note.isHidden()
    d.table.selectRow(1)
    assert d.remove_button.isEnabled()
    d.remove_button.click()
    assert d.variables() == {"wall": 3.5} and not d.remove_button.isEnabled()


def test_enter_adds_a_variable_and_ok_keeps_one_still_typed(win):
    d = appmod.VariablesDialog(win, {})
    d.show()
    d.activateWindow()
    d.name_edit.setFocus()
    d.name_edit.setText("wall")
    d.value_edit.setText("3")
    QTest.keyClick(d.value_edit, Qt.Key_Return)
    assert d.variables() == {"wall": 3.0} and d.isVisible()
    d.name_edit.setText("two words")
    d.value_edit.setText("3")
    d.accept()
    assert d.isVisible() and not d.note.isHidden()
    d.name_edit.setText("depth")
    d.accept()
    assert not d.isVisible() and d.variables() == {"wall": 3.0, "depth": 3.0}


def test_the_drawing_window_fits_a_low_screen_with_nothing_cut_off(win):
    d = win.open_drawing()
    d.resize(1000, 560)
    QApplication.processEvents()
    assert d.height() == 560
    inside, port = d.side_scroll.widget(), d.side_scroll.viewport()
    assert inside.width() <= port.width() and inside.minimumSizeHint().width() <= port.width()
    d.close()
