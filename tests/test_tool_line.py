"""The ribbon along the top: the model's tabs and the sketch's, each tool a button with its drawn icon
and its name, every tool one click away; ☰ File, Save / Undo / Redo in the header; the theme recolours
the icons."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QToolButton

from rcad import icons
from rcad.app import MainWindow
from rcad.style import DARK_UI, LIGHT_UI


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.view.resize(1000, 700)
    return w


def _menu_action(w, page, group, text):
    menu = w.tool_line.groups[(page, group)].menu()
    return next(a for a in menu.actions() if text in a.text())


def _button(w, page, tab, name):
    """The ribbon button of a tool by its shown name."""
    body = w.ribbon.groups[(page, tab)].body
    return next(b for b in body.findChildren(QToolButton) if b.defaultAction() is not None
                and b.defaultAction().iconText() == name)


def test_the_ribbon_has_a_tab_for_each_kind_of_tool(qapp, monkeypatch):
    w = _window(monkeypatch)
    rb = w.ribbon
    assert rb is w.tool_line and rb.page == "model"
    assert rb.tabs_of["model"] == ["Home", "Create", "Modify", "Construct", "Assemble", "Inspect", "View", "Tools"]
    assert rb.tabs_of["sketch"] == ["Draw", "Constrain", "Modify", "Tools"]
    assert [rb.tab_bar.tabText(k) for k in range(rb.tab_bar.count())] == rb.tabs_of["model"]
    # each tool a button with its drawn icon and its name without the emoji (the menus keep the name)
    b = _button(w, "model", "Create", "Extrude")
    assert b.defaultAction().text() == "⇈ Extrude" and not b.icon().isNull()
    assert b.defaultAction().property("icon_key") == "extrude"
    modify = rb.groups[("model", "Modify")]
    assert [a.text() for a in modify.menu().actions() if a.isSeparator() and a.text()] == [
        "Shape", "Repeat", "Faces", "Bodies", "History"]
    # opening a tab shows its tools
    rb.show_tab("Assemble")
    assert rb.current_tab() == "Assemble" and rb.stack.currentWidget() is rb.groups[("model", "Assemble")].body
    # the file menu and the quick buttons
    texts = [a.text() for a in rb.file_menu.actions() if a.text()]
    assert texts[:5] == ["New project", "Open…", "Open recent", "Save", "Save as…"] and "2D drawing…" in texts
    assert len([b for b in rb.findChildren(QToolButton) if b.property("icon_key") in ("save", "undo", "redo")]) >= 3


def test_every_tool_has_a_drawn_icon(qapp, monkeypatch):
    w = _window(monkeypatch)
    missing = []
    for (page, tab), g in w.ribbon.groups.items():
        for a in g.menu().actions():
            if a.text() and not a.isSeparator() and not a.property("icon_key"):
                missing.append(f"{page}/{tab}: {a.text()}")
    assert missing == []
    assert all(k in icons.ICONS for k in icons.BY_TEXT.values()) and all(k in icons.ICONS for k in icons.BY_KIND.values())
    assert icons.label("┄ Construction (Q)") == "Construction" and icons.label("𝐓 Text") == "Text"
    assert icons.label("Horizontal") == "Horizontal" and icons.label("Rendered (materials, lights and a shadow)") == "Rendered"


def test_sketching_shows_the_sketch_tabs(qapp, monkeypatch):
    w = _window(monkeypatch)
    next(a for a in w.sketch_planes if "XZ" in a.text()).trigger()
    assert w.mode == "sketch" and w.tool_line.page == "sketch"
    assert w.ribbon.tabs_of["sketch"][0] == w.ribbon.current_tab() == "Draw"
    assert np.allclose(np.abs(w.sketch.plane.normal), (0, 1, 0))
    rect = _button(w, "sketch", "Draw", "Rectangle")
    rect.click()
    assert w.tool == "rect" and rect.isChecked() and not _button(w, "sketch", "Draw", "Select").isChecked()
    w.sketch.add_rect(0, 0, 10, 10)
    w.sketch.solve()
    exit_button = next(b for b in w.ribbon.pages["sketch"].findChildren(QToolButton)
                       if b.defaultAction() is not None and "Exit" in b.defaultAction().text())
    exit_button.click()
    assert w.mode == "model" and w.tool_line.page == "model"


def test_the_ribbon_stays_while_a_tool_is_open(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.show()
    assert w.ribbon.isVisibleTo(w)
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.solve()
    w.finish_sketch()
    _menu_action(w, "model", "Create", "Extrude").trigger()
    assert w.tool_bar.active and w.ribbon.isVisibleTo(w)
    w.tool_bar.finish()
    assert w.tool_line.page == "model"


def test_constrain_and_modify_reach_the_tools(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.solve()
    w.view.sketch_sel = {("l", 0)}
    _button(w, "sketch", "Constrain", "Distance").click()
    assert w.tool_bar.active
    w.tool_bar.finish()
    assert w.sketch.constraints[-1].kind == "distance"
    n = len(w.sketch.lines)
    w.view.sketch_sel = {("l", 0)}
    _menu_action(w, "sketch", "Modify", "Delete selection").trigger()
    assert len(w.sketch.lines) == n - 1


def test_the_theme_recolours_the_icons_and_panels(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.set_theme("light", save=False)
    b = _button(w, "model", "Create", "Extrude")
    light = b.icon().pixmap(24, 24).toImage()
    assert "#ribbonBody" in w.styleSheet() and LIGHT_UI.panel in w.styleSheet()
    w.set_theme("dark", save=False)
    dark = b.icon().pixmap(24, 24).toImage()
    assert light != dark and DARK_UI.panel in w.styleSheet()
    # the history's rows have their step's icon, and the picked step's details show under them
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.solve()
    w.finish_sketch()
    w.extrude()
    w.tool_bar.finish()
    w.features.setCurrentRow(1)
    assert not w.features.item(1).icon().isNull()
    assert "Extrude" in w.step_info.text() and "Built from" in w.step_info.text()


def test_the_right_click_menu_and_the_settings_bar_have_icons_too(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.solve()
    w.finish_sketch()
    w.extrude()
    w.tool_bar.finish()
    from rcad.tool_bar import Choice
    bar = w.tool_bar
    bar.begin("Try", [Choice("mode", "Operation", w.model_tools.EXTRUDE_MODES, "auto")],
              lambda v: None, lambda: None, lambda: None)
    button, item = bar.choices["mode"]
    assert not bar.tick.icon().isNull() and not bar.cross.icon().isNull()
    assert button.icon().isNull()  # (Auto: a word only)
    shown = {}
    for _ in range(3):  # each operation with its own icon
        bar._cycle("mode")
        shown[item.current] = button.icon().pixmap(20, 20).toImage()
    assert set(shown) == {"add", "cut", "new"} and not button.icon().isNull()
    assert shown["add"] != shown["cut"] and shown["cut"] != shown["new"]
    bar.end()
    # the selection's tools: every one with an icon, its name without the symbol
    top = next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is not None and f.normal[2] > 0.9)
    w.view.sel_faces = {top}
    assert w.selector._open_selection_menu(500, 350)
    acts = [a for a in w.selection_menu.actions() if not a.isSeparator()]
    assert acts and all(not a.icon().isNull() for a in acts)
    assert all(a.text() == icons.label(a.data()) for a in acts)
    assert all(icons.for_action(l) in icons.ICONS for l in ["📏 Scale", "━ Normal geometry", "⟀ Tilt", "⏸ Stop"])


def test_the_sketch_tabs_fit_without_a_scrollbar(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.resize(1300, 860)
    w.show()
    w.new_sketch()
    qapp.processEvents()
    r = w.ribbon
    # Constrain: captioned panels of small tools (no row of big ones running off the side)
    body = r.groups[("sketch", "Constrain")].body
    captions = [l.text() for l in body.findChildren(QLabel) if l.objectName() == "panelCaption"]
    assert captions == ["Relations", "Dimensions", "Placement"]
    for name in ("Tangent", "Concentric", "Symmetry", "Point on line"):
        assert _button(w, "sketch", "Constrain", name).property("big") is False
    assert _button(w, "sketch", "Constrain", "Marks").property("big") is True
    for tab in ("Draw", "Constrain", "Modify"):
        r.show_tab(tab)
        qapp.processEvents()
        assert not r.compact and not r.scroll.horizontalScrollBar().isVisible(), tab
        assert r.stack.currentWidget().minimumSizeHint().width() <= r.scroll.viewport().width(), tab
    # the tab bar has room for the open tab's bold name (no scroll arrows hiding "Tools")
    bold = QFont(r.tab_bar.font())
    bold.setWeight(QFont.DemiBold)
    extra = QFontMetrics(bold).horizontalAdvance("Tools") - QFontMetrics(r.tab_bar.font()).horizontalAdvance("Tools")
    qapp.processEvents()
    assert r.tab_bar.extra >= extra and r.tab_bar.width() >= r.tab_bar.sizeHint().width()
    assert w.minimumSizeHint().width() < 1000  # (asked for, not required: a narrow window still works)
    # too little room: the small tools show their icons alone (names in the tooltips), and back
    r.show_tab("Constrain")
    wide = r.stack.currentWidget().minimumSizeHint().width()
    r.scroll.setFixedWidth(wide - 100)
    qapp.processEvents()
    r._fit()
    tangent = _button(w, "sketch", "Constrain", "Tangent")
    assert r.compact and tangent.toolButtonStyle() == Qt.ToolButtonIconOnly and tangent.toolTip()
    assert r.stack.currentWidget().minimumSizeHint().width() < wide - 100
    r.scroll.setMinimumWidth(0)
    r.scroll.setMaximumWidth(16777215)
    qapp.processEvents()
    r._fit()
    assert not r.compact and tangent.toolButtonStyle() == Qt.ToolButtonTextBesideIcon


def test_home_has_the_everyday_tools_and_sketch_picks_its_plane(qapp, monkeypatch):
    w = _window(monkeypatch)
    names = [a.iconText() for a in w.ribbon.groups[("model", "Home")].menu().actions() if a.text() and not a.isSeparator()]
    assert names == ["Sketch", "Extrude", "Cut", "Revolve", "Push/Pull", "Fillet", "Chamfer", "Hole", "Pattern", "Mirror step", "Plane"]
    assert w.ribbon.current_tab() == "Home"
    b = _button(w, "model", "Home", "Sketch")
    assert b.popupMode() == QToolButton.MenuButtonPopup  # (the button sketches, its arrow picks the plane)
    assert [a.text() for a in b.defaultAction().menu().actions()] == [a.text() for a in w.sketch_planes]
    b.click()
    assert w.mode == "sketch" and np.allclose(w.sketch.plane.normal, (0, 0, 1))


def test_a_failed_step_is_drawn_in_red(qapp, monkeypatch):
    """(The panel's style used to win over the row's own colour.)"""
    from PySide6.QtGui import QColor
    w = _window(monkeypatch)
    w.set_theme("dark", save=False)
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.finish_sketch()
    w.extrude()
    w.tool_bar.finish()
    w.features.resize(320, 300)

    def reds():
        img = w.features.viewport().grab(w.features.visualItemRect(w.features.item(1))).toImage()
        cs = [QColor(img.pixel(x, y)) for x in range(60, img.width()) for y in range(img.height())]
        return sum(c.red() > 150 and c.green() < 100 and c.blue() < 100 for c in cs)
    assert reds() == 0
    w.doc.errors[1] = "no good"
    w.refresh()
    assert reds() > 20
