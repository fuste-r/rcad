"""Variable tags on the model: a tag wherever a variable acts (sketch dimensions and step sizes typed
with it), clicked to type a value or dragged to change it with the model following; and step sizes
typed with variables now follow them."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Constraint, Sketch, standard_plane


def make_doc(height_expr=None):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 10, 10)
    sk.constraints += [Constraint("fixed", [0]), Constraint("expression", [0, 1], expression="wall")]
    ext = Feature("extrude", sketch_ref=0, value=8.0)
    if height_expr:
        ext.exprs = {"value": [height_expr, "length"]}
    doc = Document([Feature("sketch", "Base", sketch=sk), ext], variables={"wall": 10.0, "h": 8.0})
    doc.follow_variables(doc.variables)
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = make_doc("h * 2")
    win.rebuild()
    return win


def test_step_sizes_follow_variables():
    doc = make_doc("h * 2")
    assert doc.features[1].value == pytest.approx(16)
    assert doc.part.volume == pytest.approx(10 * 10 * 16)
    changed = doc.follow_variables({"wall": 20.0, "h": 5.0})
    assert changed == [0, 1]
    doc.rebuild()
    assert doc.part.volume == pytest.approx(20 * 10 * 10)


def test_follow_variables_changes_nothing_when_it_fails():
    doc = make_doc("h * 2")
    with pytest.raises(ValueError):
        doc.follow_variables({"wall": 10.0})  # h is gone: the extrude's size can't be worked out
    assert doc.variables == {"wall": 10.0, "h": 8.0} and doc.features[1].value == pytest.approx(16)


def test_exprs_survive_save_and_load(tmp_path):
    doc = make_doc("h + 1in")
    path = str(tmp_path / "v.rcad")
    doc.save(path)
    again = Document.load(path)
    assert again.features[1].exprs == {"value": ["h + 1in", "length"]}
    assert again.part.volume == pytest.approx(100 * (8 + 25.4))


def test_variable_uses():
    doc = make_doc("h * 2")
    cid = len(doc.features[0].sketch.constraints) - 1
    assert doc.variable_uses() == {"wall": [(0, cid)], "h": [(1, None)]}


def test_tags_show_where_each_variable_acts(w):
    places = w.variable_places()
    cid = len(w.doc.features[0].sketch.constraints) - 1
    assert sorted((p.name, p.step, p.cid) for p in places) == [("h", 1, None), ("wall", 0, cid)]
    w._place_variable_tags()
    tags = w.visible_variable_tags()
    assert sorted(t.text() for t in tags) == ["h = 8 mm", "wall = 10 mm"]
    h = next(t for t in tags if t.place.name == "h")
    assert "step 1" in h.toolTip()
    w.show_variable_tags = False
    w._place_variable_tags()
    assert not w.visible_variable_tags()


def test_typing_into_a_tag(w):
    w._place_variable_tags()
    tag = next(t for t in w.visible_variable_tags() if t.place.name == "h")
    w.edit_variable_tag(tag)
    ed = w._var_editor
    assert ed is not None and ed.text() == "8mm"
    ed.setText("wall / 2")  # other variables work
    ed.returnPressed.emit()
    assert w._var_editor is None
    assert w.doc.variables["h"] == pytest.approx(5)
    assert w.doc.part.volume == pytest.approx(10 * 10 * 10)
    w.undo()
    assert w.doc.variables["h"] == pytest.approx(8)
    assert w.doc.part.volume == pytest.approx(10 * 10 * 16)


def _mouse(kind, x, buttons, mods=Qt.NoModifier):
    t = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    button = Qt.NoButton if kind == "move" else Qt.LeftButton
    return QMouseEvent(t, QPointF(5, 5), QPointF(x, 5), button, buttons, mods)


def test_dragging_a_tag_changes_the_variable_live_and_is_one_undo_step(w):
    w._place_variable_tags()
    tag = next(t for t in w.visible_variable_tags() if t.place.name == "wall")
    undo = len(w._undo)
    tag.mousePressEvent(_mouse("press", 100, Qt.LeftButton))
    tag.mouseMoveEvent(_mouse("move", 120, Qt.LeftButton))  # 20 px at 0.1 mm a pixel
    assert w.doc.variables["wall"] == pytest.approx(12)
    assert w.doc.part.volume == pytest.approx(12 * 10 * 16)
    tag.mouseMoveEvent(_mouse("move", 150, Qt.LeftButton))
    assert w.doc.variables["wall"] == pytest.approx(15)
    tag.mouseReleaseEvent(_mouse("release", 150, Qt.NoButton))
    assert w._var_scrub is None and len(w._undo) == undo + 1
    w.undo()
    assert w.doc.variables["wall"] == pytest.approx(10)
    assert w.doc.part.volume == pytest.approx(10 * 10 * 16)


def test_a_click_without_moving_opens_the_editor(w):
    w._place_variable_tags()
    tag = w.visible_variable_tags()[0]
    tag.mousePressEvent(_mouse("press", 100, Qt.LeftButton))
    tag.mouseReleaseEvent(_mouse("release", 100, Qt.NoButton))
    assert w._var_editor is not None
    w.close_variable_editor()


def test_a_value_the_sketch_cant_take_is_skipped(w):
    w.scrub_variable("wall", -5.0)  # a negative side: the sketch can't be solved... or flips
    w.end_variable_scrub()
    assert w.doc.part is not None


def test_settings_bar_keeps_a_size_typed_with_a_variable(w):
    w.doc.features[1].exprs = {}
    w._extrude_session(w.doc.features[1], "Edit", new=False)
    bar = w.tool_bar
    assert bar.active
    bar.fields["distance"].setText("h + 2")
    bar.finish()
    f = w.doc.features[1]
    assert f.exprs == {"value": ["h + 2", "length"]} and f.value == pytest.approx(10)
    w._extrude_session(f, "Edit", new=False)  # editing again shows the formula
    assert bar.fields["distance"].text() == "h + 2"
    bar.fields["distance"].setText("7")  # a plain number forgets it
    bar.finish()
    assert f.exprs == {} and f.value == pytest.approx(7)
