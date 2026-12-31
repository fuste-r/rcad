"""What went wrong is told on a card at the bottom of the view, not in a box that stops the work; and what lies
over the view (dimensions, marks, the view cube's buttons) shares the interface's colours."""
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import picks, style
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane


def rect(x0, y0, x1, y1):
    sk = Sketch(SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(x0, y0, x1, y1)
    return sk


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])

    def box(*a, **k):
        raise AssertionError(f"a message box: {a[2]}")
    for kind in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, box)
    w = MainWindow()
    w.view.resize(1000, 700)
    w.doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 40, 20)), Feature("extrude", sketch_ref=0, value=10.0)])
    w.rebuild()
    return w


def test_a_step_that_fails_is_told_and_goes_at_the_next_change(win):
    w = win
    assert not w.commit(Feature("chamfer", value=500.0, edges=[(20, 0, 0)]))
    assert w.picks.title.text() == "Chamfer didn't work" and "too large" in w.picks.text.text()
    assert not w.picks.sign.isHidden() and not w.picks._timer.isActive() and len(w.doc.features) == 2
    assert not w.statusBar().currentMessage()
    assert w.commit(Feature("chamfer", value=1.0, edges=[(20, 0, 0)]))
    assert w.picks.isHidden()


def test_esc_closes_what_was_told(win):
    win.picks.tell("Export failed", "no room on the disk")
    assert win.picks.text.text() == "No room on the disk"
    win.cancel()
    assert win.picks.isHidden()


def test_a_long_list_is_cut_short_and_long_lines_wrap(win):
    p = win.picks
    p.tell("Interference", "\n".join(f"line {k}" for k in range(20)), wrong=False)
    assert p.text.text().count("\n") == picks.MOST_LINES - 1 and p.text.text().endswith("… and 14 more") and p.sign.isHidden()
    p.tell("Import failed", "part.step can't be read. " + "It is very long. " * 20)
    assert p.width() <= picks.WIDEST and p.text.wordWrap() and p.text.text().startswith("part.step")
    p.say("Fillet", "Something else")
    assert p.sign.isHidden() and not p.text.wordWrap()


def test_bodies_that_do_not_overlap(win):
    win.assembly.check_interference()
    assert win.picks.text.text() == "There's only one body." and win.picks.sign.isHidden()


def test_a_file_that_cannot_be_read(win, tmp_path):
    bad = tmp_path / "bad.step"
    bad.write_text("nothing")
    assert not win.import_file(str(bad))
    assert win.picks.title.text() == "Import failed" and not win.picks.sign.isHidden()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_marks_and_dimensions_share_the_colours(win, theme):
    w = win
    w.set_theme(theme, save=False)
    c = style.ui(theme == "dark")
    w.enter_sketch(0)
    w.view._sync_dim_labels()
    mark = next(m for m in w.view._mark_labels if m.cid >= 0)
    for look, colour in (("normal", c.accent), ("conflict", style.WARNING)):
        mark.set_look(look)
        assert colour in mark.styleSheet()
    mark.set_look("hover")
    lit = "rgb({}, {}, {})".format(*(round(v * 255) for v in w.view.theme.sketch_select))
    assert lit in mark.styleSheet() and style.WARNING not in mark.styleSheet()


def test_the_cube_buttons_are_drawn_in_the_themes_colour(win):
    def ink():
        img = win.view.cube_buttons["views"].icon().pixmap(32, 32).toImage()
        return max(img.pixelColor(x, y).lightness() for x in range(img.width()) for y in range(img.height())
                   if img.pixelColor(x, y).alpha() > 250)
    win.set_theme("light", save=False)
    light = ink()
    win.set_theme("dark", save=False)
    assert ink() > light + 80
    assert all(not b.text() and not b.icon().isNull() and b.accessibleName() for b in win.view.cube_buttons.values())
