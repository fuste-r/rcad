"""The project's own materials: kept with the project and through undo, listed with the built-in
ones, drawn in their colour and see-through, and weighed by ⚖ Mass and parts lists."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Box, Pos
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from rcad import imports, mass, rendering
from rcad.kernel import Document, Feature


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def two_blocks():
    doc = Document([comp("left", Pos(-10, 0, 0) * Box(10, 10, 10)), comp("right", Pos(10, 0, 0) * Box(10, 10, 10))])
    doc.rebuild()
    return doc


def test_a_material_of_the_projects_own(tmp_path):
    doc = two_blocks()
    key = doc.add_material("Oak", (0.6, 0.4, 0.2), density=0.75, shine=0.1)
    assert key == "my:oak" and doc.add_material("Oak") == "my:oak-2"
    name, colour, spec, shininess, alpha = rendering.material(key, doc.materials)
    assert name == "Oak" and colour == (0.6, 0.4, 0.2) and alpha == 1.0 and spec < 0.2
    assert rendering.material(key) == rendering.MATERIALS["plastic"]  # (not known without the project's list)
    doc.set_look(0, material=key)
    assert mass.density(doc.body_looks()[0], doc.materials) == 0.75
    assert mass.material_name(doc.body_looks()[0], doc.materials) == "Oak"
    path = str(tmp_path / "m.rcad")
    doc.save(path)
    again = Document.load(path)
    assert again.materials == doc.materials and again.body_looks()[0]["material"] == key
    # a project file's nonsense is left out
    doc.set_materials({"my:a": {"name": "A", "color": [1, 0, 0], "density": 2}, "oak": {"name": "no my:"},
                       "my:b": {"name": "B", "density": -1}, "my:c": {"color": "red"}})
    assert list(doc.materials) == ["my:a"] and doc.materials["my:a"]["shine"] == 0.3


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = two_blocks()
    win.rebuild()
    return win


def test_the_materials_window_the_menu_and_undo(w):
    tool = w.materials_tool
    dlg = tool.show()
    assert "No materials" in tool.note.text()
    key = tool.new("Smoked glass", (0.2, 0.2, 0.25), density=2.6, shine=0.9, clear=True)
    assert w.dirty and tool.table.rowCount() == 1
    # listed in ✨ Material… after the built-in ones, and given to a body
    w.select_bodies([1])
    w.choose_material()
    words = [a.text() for a in w.material_menu.actions()]
    assert words[len(rendering.MATERIALS) + 1] == "Smoked glass" and words[-1] == "Materials…"
    w.set_body_material(key)
    assert w.doc.body_looks()[1]["material"] == key
    groups = w.view.material_groups()
    assert key in groups and len(groups[key][1]) > 0 and len(groups[key][0]) == 0  # see-through
    assert "Mass 2.6 g" in w.sel_tag.text()
    # changed in the table: the view and the mass follow
    t = tool.table
    assert t.item(0, 5).text() == "1"
    t.item(0, 2).setText("3")
    assert w.doc.materials[key]["density"] == 3.0 and "Mass 3 g" in w.sel_tag.text()
    t = tool.table
    t.item(0, 4).setCheckState(Qt.Unchecked)
    assert w.doc.materials[key]["clear"] is False
    groups = w.view.material_groups()
    assert len(groups[key][0]) > 0 and len(groups[key][1]) == 0  # (solid now)
    t = tool.table
    t.item(0, 0).setText("Smoked")
    assert w.doc.materials[key]["name"] == "Smoked"
    tool.table.item(0, 2).setText("-4")  # (not a density: nothing changes)
    assert w.doc.materials[key]["density"] == 3.0
    # undo goes back a change at a time, the window following
    w.undo()
    assert w.doc.materials[key]["name"] == "Smoked glass" and tool.table.item(0, 0).text() == "Smoked glass"
    # removed: its body is plastic again (it keeps the name, should the material come back by undo)
    w.select_bodies([1])  # (undo cleared the selection)
    tool.remove(key)
    assert key not in w.doc.materials and "Mass 1.05 g" in w.sel_tag.text()
    w.undo()
    assert key in w.doc.materials
    dlg.close()
