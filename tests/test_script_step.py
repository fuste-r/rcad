"""Script steps: a history step whose shape a Python script makes, run again on every rebuild with
the variables at hand; a project's scripts aren't run until they are agreed to."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import script_step
from rcad.kernel import Document, Feature

PEGS = "result = bd.Compound([bd.Pos(i * pitch, 0, 0) * bd.Cylinder(2, 6) for i in range(int(count))])\n"


@pytest.fixture(autouse=True)
def fresh_trust():
    script_step.forget()
    yield
    script_step.forget()


def test_a_script_makes_its_shape_and_follows_the_variables():
    doc = Document([Feature("script", "Pegs", script=script_step.new_script(PEGS))])
    doc.variables = {"pitch": 10.0, "count": 3.0, "unused": 1.0}
    doc.rebuild()
    assert "not run" in doc.errors[0] and doc.part is None  # (not agreed to yet)
    script_step.trust(PEGS)
    doc.features[0].version += 1
    doc.rebuild()
    assert doc.errors == {} and len(doc.part.solids()) == 3
    assert doc.follow_variables({"pitch": 10.0, "count": 5.0, "unused": 1.0}) == [0]
    doc.rebuild()
    assert len(doc.part.solids()) == 5
    assert doc.follow_variables({"pitch": 10.0, "count": 5.0, "unused": 2.0}) == []  # (it doesn't name it)
    uses = doc.variable_uses()
    assert uses["count"] == [(0, None)] and uses["unused"] == []
    assert doc.features[0].label() == "Script, 1 line (new body)"
    # kept in the project file (never the agreement to run it)
    d = doc.to_dict()
    assert d["features"][0]["script"] == {"code": PEGS, "op": "new"} and "trusted" not in str(d)
    again = Document.from_dict(d, rebuild=False)
    assert again.features[0].script == {"code": PEGS, "op": "new"}


def test_add_cut_and_what_goes_wrong():
    from build123d import Box
    from rcad import imports
    block = Feature("import", "Block", imported={"name": "b", "format": "step", "bodies": 1,
                                                  "brep": imports.pack(Box(20, 20, 10))})
    hole = "result = bd.Cylinder(r, 20)\n"
    script_step.trust(hole)
    doc = Document([block, Feature("script", "Hole", script=script_step.new_script(hole, "cut"))])
    doc.variables = {"r": 3.0}
    doc.rebuild()
    import math
    assert doc.part.volume == pytest.approx(4000 - math.pi * 9 * 10, rel=1e-3)
    doc.features[1].script = script_step.new_script(hole, "add")
    doc.features[1].version += 1
    doc.rebuild()
    assert len(doc.part.solids()) == 1 and doc.part.volume > 4000
    with pytest.raises(script_step.ScriptError, match="line 2: ZeroDivisionError"):
        script_step.run("x = 1\ny = 1 / 0\n", {})
    with pytest.raises(script_step.ScriptError, match="line 1: "):
        script_step.run("result = (\n", {})
    with pytest.raises(script_step.ScriptError, match="didn't set `result`"):
        script_step.run("x = 1\n", {})
    with pytest.raises(script_step.ScriptError, match="no solid"):
        script_step.run("result = bd.Edge.make_line((0, 0), (1, 1))\n", {})
    assert script_step.names_used("w = params['width']  # height\n", {"width": 1, "height": 2}) == ["width"]


def test_the_window_writes_runs_and_asks_before_a_projects_scripts(monkeypatch, tmp_path):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc.variables = {"pitch": 8.0, "count": 2.0}
    tool = w.script_tool
    tool.open()
    assert tool.name.text() == "Script 1" and "result" in tool.code.toPlainText()
    tool.code.setPlainText("result = bd.Box(1, 1, \n")
    tool._ok()
    assert "line" in tool.error.text() and w.doc.features == [] and tool.dialog.isVisible()
    tool.code.setPlainText(PEGS)
    tool._ok()
    assert not tool.dialog.isVisible() and len(w.doc.part.solids()) == 2
    assert w.doc.features[0].kind == "script" and w._undo
    w.set_variables({"pitch": 8.0, "count": 4.0}) if hasattr(w, "set_variables") else (
        w.doc.follow_variables({"pitch": 8.0, "count": 4.0}), w.rebuild())
    assert len(w.doc.part.solids()) == 4
    w.edit_feature(w.features.item(0))
    assert tool.dialog.isVisible() and tool.index == 0 and tool.code.toPlainText() == PEGS
    tool.dialog.reject()
    # saved and opened again: asked about first
    path = str(tmp_path / "pegs.rcad")
    w.doc.save(path)
    script_step.forget()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    w._load(Document.load(path, rebuild=False), path)
    assert asked and "1 script step" in asked[0] and 0 in w.doc.errors and w.doc.part is None
    tool.open(0)
    assert "hasn't been run" in tool.note.text()
    tool._ok()  # read, and run
    assert w.doc.errors == {} and len(w.doc.part.solids()) == 4
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    script_step.forget()
    w._load(Document.load(path, rebuild=False), path)
    assert w.doc.errors == {} and len(w.doc.part.solids()) == 4
