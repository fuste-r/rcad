"""The status bar says what the mouse does now, and tick boxes can be seen in both themes."""
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QStyleOptionViewItem

from rcad import mouse_hints, navigation, picks, step_rows, style
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane


@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow()
    w.view.resize(1000, 700)
    sk = Sketch(SketchPlane((0, 0, 0), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(0, 0, 40, 20)
    w.doc = Document([Feature("sketch", "A", sketch=sk), Feature("extrude", sketch_ref=0, value=10.0)])
    w.rebuild()
    return w


def said(w, mods=Qt.NoModifier):
    return dict(mouse_hints.hints(w, mods))


def test_what_is_under_the_pointer_decides(win):
    w, v = win, win.view
    assert said(w) == {"Drag": "turn the view", "Middle-drag": "slide it", "Wheel": "zoom"}
    v.hover_face = 0
    assert said(w)["Click"] == "pick the face" and said(w)["Double-click"] == "the whole body"
    v.sel_faces = {0}
    assert said(w)["Drag"] == "pull it out or push it in" and "Click" not in said(w)
    assert said(w, Qt.ControlModifier)["Ctrl+click"] == "drop the face"
    v.hover_face, v.hover_edge = None, 1
    assert said(w)["Drag"].startswith("round it") and said(w)["Click"] == "pick the edge"
    v.sel_edges = {2}  # (a drag on another edge would turn the view)
    assert said(w)["Drag"] == "turn the view"


@pytest.mark.parametrize("preset", list(navigation.PRESETS))
def test_the_drags_are_those_of_the_navigation_chosen(win, preset):
    win.view.nav.preset = preset
    turn, slide = mouse_hints.drag_for(preset, "orbit"), mouse_hints.drag_for(preset, "pan")
    assert turn and slide
    got = said(win)
    assert got["Drag" if preset == "rcad" else turn] == "turn the view" and got[slide] == "slide it"


def test_a_waiting_or_open_tool_says_how_to_go_on(win):
    w = win
    w.picks.ask("Fillet", "Click the edges", picks.EDGES, lambda: None)
    assert said(w)["Click"] == "pick an edge" and said(w)["Right-click"] == "cancel"
    w.picks.close_card()
    w.edit_feature(w.features.item(1))
    assert said(w)["Enter"] == "keep it" and said(w)["Right-click"] == "cancel"
    w.tool_bar.cancel()
    assert "Enter" not in said(w)


def test_each_step_of_drawing(win):
    w = win
    w.enter_sketch(0)
    assert said(w)["Right-click"] == "finish the sketch"
    w.set_tool("line")
    assert said(w)["Click"] == "start the line" and said(w)["Ctrl"] == "without snapping"
    w.pending = (None, (0.0, 0.0))
    assert said(w)["Click"] == "end it and start the next" and said(w)["Right-click"] == "stop here"
    w.set_tool("arc")
    assert said(w)["Click"] == "place the centre"
    w.pending = (None, (0.0, 0.0))
    assert said(w)["Click"] == "place the start"
    w.sketcher._arc_start = (None, (5.0, 0.0), None)
    assert said(w)["Click"] == "end the arc"


def test_every_sketch_tool_has_its_words(win):
    w = win
    w.enter_sketch(0)
    for name in w.tool_actions:
        if name != "select":
            assert name == "mirror" or name in mouse_hints.ONE_CLICK or (name in mouse_hints.FIRST and name in mouse_hints.NEXT), name
            w.set_tool(name)
            assert said(w)


def test_hints_give_way_to_a_message(win):
    w = win
    w.resize(1300, 800)
    w.statusBar().resize(1300, 24)
    w.view.hover_edge = 1
    w.statusBar().clearMessage()
    w.mouse_hints.refresh()
    every = len(w.mouse_hints.shown)
    assert every == len(mouse_hints.hints(w)) and "round it" in w.mouse_hints.label.text()
    w.statusBar().showMessage("x" * 110)
    w.mouse_hints.refresh()
    assert len(w.mouse_hints.shown) < every
    w.statusBar().showMessage("x" * 400)
    w.mouse_hints.refresh()
    assert w.mouse_hints.shown == [] and w.mouse_hints.label.minimumWidth() == 1


@pytest.mark.parametrize("c", [style.LIGHT_UI, style.DARK_UI])
def test_an_empty_tick_box_stands_out(win, c, monkeypatch):
    monkeypatch.setattr(step_rows.CheckDelegate, "colours", c)
    rows = QListWidget()
    delegate = step_rows.CheckDelegate(rows)
    seen = []
    for state in (Qt.Unchecked, Qt.PartiallyChecked, Qt.Checked):
        item = QListWidgetItem("A step")
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(state)
        rows.addItem(item)
        image = QImage(120, 24, QImage.Format_RGB32)
        image.fill(QColor(c.panel))
        opt = QStyleOptionViewItem()
        opt.rect, opt.widget, opt.font = QRect(0, 0, 120, 24), rows, rows.font()
        painter = QPainter(image)
        delegate.draw_box(painter, opt, rows.indexFromItem(item))
        painter.end()
        shades = {image.pixelColor(x, y).name() for x in range(30) for y in range(24)}
        seen.append(shades)
        panel = QColor(c.panel).lightness()
        assert max(abs(QColor(s).lightness() - panel) for s in shades) > 60
    assert c.accent in seen[2] and c.accent not in seen[0]
