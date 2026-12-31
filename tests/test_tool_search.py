"""Finding a tool by name (Ctrl+F or /), and the tools' tooltips with their keys."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from rcad import shortcuts
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.tool_search import fit


@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow()
    w.view.resize(1000, 700)
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 20)
    w.doc = Document([Feature("sketch", "A", sketch=sk), Feature("extrude", sketch_ref=0, value=10.0)])
    w.rebuild()
    yield w
    shortcuts.reset()


def names(w, query):
    return [t[0] for t in w.tool_search.found(query)]


def test_how_well_a_tool_fits():
    assert fit("fil", "Fillet") == 0
    assert fit("bod sp", "Split body") < fit("bod sp", "Something", "split body")
    assert fit("round", "Fillet", "round radius") is not None and fit("zebra", "Fillet", "round") is None


@pytest.mark.parametrize("typed, first", [("fill", "Fillet"), ("round", "Fillet"), ("cut", "Cut"), ("subtract", "Cut"),
                                          ("bevel", "Chamfer"), ("split", "Split body"), ("stl", "Import…"), ("weight", "Mass"),
                                          ("undo", "Undo"), ("yz", "On YZ"), ("standard", "Standard part…")])
def test_what_is_typed_finds_the_tool(win, typed, first):
    assert names(win, typed)[0] == first


def test_each_tool_is_listed_once_with_its_tab_and_key(win):
    every = win.tool_search.tools("model")
    assert len({id(t[3]) for t in every}) == len(every) > 60
    by = {t[0]: t for t in every}
    assert by["Fillet"][1:3] == ("Modify", "F") and by["Cut"][1:3] == ("Create", "Shift+E")
    assert by["Save"][1:3] == ("File", "Ctrl+S")
    assert "Find a tool" not in by


def test_typing_and_enter_starts_it(win):
    w = win
    w.view.sel_edges = {0}
    QTest.keyClicks(w.view, "/")
    s = w.tool_search
    assert not s.isHidden() and names(w, "")[:2] == ["Sketch", "Extrude"]  # (nothing typed: the everyday tools)
    QTest.keyClicks(s.box, "fil")
    assert s.list.currentItem().text() == "Fillet"
    QTest.keyClick(s.box, Qt.Key_Return)
    assert s.isHidden() and w.tool_bar.active and w.doc.features[-1].kind == "fillet"


def test_arrows_pick_and_esc_puts_it_away(win):
    w = win
    s = w.tool_search
    w.find_tool()
    QTest.keyClicks(s.box, "body")
    assert s.list.count() > 2
    second = s.list.item(1).text()
    QTest.keyClick(s.box, Qt.Key_Down)
    assert s.list.currentItem().text() == second
    QTest.keyClick(s.box, Qt.Key_Up)
    QTest.keyClick(s.box, Qt.Key_Up)
    assert s.list.currentRow() == s.list.count() - 1
    w.view.sel_faces = {0}
    QTest.keyClick(s.box, Qt.Key_Escape)
    assert s.isHidden() and w.view.sel_faces == {0}  # (only the box is closed)


def test_a_sketch_has_its_own_tools_and_says_where_others_are(win):
    w = win
    s = w.tool_search
    w.find_tool()
    s.box.setText("polygon")
    assert s.list.isHidden() and "Polygon: in a sketch" in s.none.text()
    s.box.setText("qqqq")
    assert s.none.text() == "No tool like that."
    w.enter_sketch(0)
    assert names(w, "polygon") == ["Polygon"] and names(w, "exit") == ["Exit sketch"]
    w.find_tool()
    s.box.setText("circle")
    s.run()
    assert w.tool == "circle"


def test_tooltips_show_the_key_and_follow_a_change(win):
    w = win
    fillet = next(a for p, _t, a in w.ribbon.tools() if p == "model" and "Fillet" in a.text())
    assert "<b>Fillet</b>" in fillet.toolTip() and ">F<" in fillet.toolTip() and "Round the selected edges" in fillet.toolTip()
    assert ">L<" in w.tool_actions["line"].toolTip()
    assert shortcuts.set_key("model", "fillet", "G") is None
    w.refresh_tips()
    assert ">G<" in fillet.toolTip() and fillet.toolTip().count("Round") == 1
    w.view.sel_edges = {0}
    w._update_regions()
    assert ">G<" in next(b for b in w.quick.buttons if b.property("label") == "◐ Fillet").toolTip()


def test_the_keys_named_are_real(win):
    known = {a for _m, _k, _w, a in shortcuts.SHORTCUTS}
    from rcad import icons
    for mode, tools in shortcuts.TOOLS.items():
        there = {icons.label(a.text()) for p, _t, a in win.ribbon.tools() if p == mode}
        for name, action in tools.items():
            assert action in known, name
            assert name in there or name in ("Move", "Mirror"), (mode, name)  # (as the quick buttons call them)
