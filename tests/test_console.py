"""🐍 Console and macros: Python against the model, each run one undo step (and nothing kept of one
that fails); macros kept with the project, asked about before one that came with a file first runs."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from build123d import Box
from PySide6.QtWidgets import QApplication

from rcad import imports
from rcad.kernel import Document, Feature


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = Document([Feature("component", "block", imported={"name": "block", "format": "step", "bodies": 1,
                                                                "brep": imports.pack(Box(10, 10, 10))})])
    win.rebuild()
    win._undo.clear()
    return win


def test_lines_run_against_the_model_and_undo(w):
    c = w.console
    w.open_console()
    assert c.run_line("len(bodies())")
    assert c.text().endswith(">>> len(bodies())\n1")
    assert c.run_line('k = add(bd.Pos(20, 0, 0) * bd.Box(5, 5, 5), "Cube")')
    assert len(w.doc.part.solids()) == 2 and w.doc.features[-1].name == "Cube" and w.dirty
    assert len(w._undo) == 1  # (one step)
    assert c.run_line("k") and c.text().endswith("\n1")  # (names are kept between lines)
    assert c.run_line("round(mass().volume)") and c.text().endswith("\n1125")
    w.undo()
    assert len(w.doc.part.solids()) == 1
    # an error: said, and nothing of what it did kept
    n = len(w.doc.features)
    assert not c.run_line('add(bd.Box(2, 2, 2), "Half"); 1 / 0')
    assert "ZeroDivisionError" in c.text() and "Nothing was changed." in c.text()
    assert len(w.doc.features) == n and len(w._undo) == 0
    assert not c.run_line("add(42)") and "build123d shape" in c.text()
    # history: ↑ brings back what was typed
    c._recall(1)
    assert c.line.text() == "add(42)"


def test_variables_and_steps_from_a_line(w):
    c = w.console
    w.doc.variables = {"side": 10.0}
    assert c.run_line('var("side", 25)')
    assert w.doc.variables["side"] == 25.0
    ok, said = c.run('steps()')
    assert ok and "block" in said
    ok, said = c.run('change(0, offset=(5.0, 0.0, 0.0))')
    assert ok and w.doc.part.solids()[0].center().X == pytest.approx(5.0)
    ok, said = c.run('change(0, nonsense=1)')
    assert not ok and "has no 'nonsense'" in said
    ok, said = c.run('var("missing")')
    assert not ok and "no variable 'missing'" in said


def test_macros_are_kept_with_the_project_and_asked_about_when_opened(w, tmp_path, monkeypatch):
    c = w.console
    w.open_console()
    c.run_line('add(bd.Pos(0, 20, 0) * bd.Cylinder(3, 6), "Peg")')
    d = c.edit_macro(None)  # (a new one starts from what was typed)
    assert "Cylinder(3, 6)" in d.code_edit.toPlainText()
    d.title_edit.setText("Peg")
    d.save()
    assert w.doc.macros == {"Peg": 'add(bd.Pos(0, 20, 0) * bd.Cylinder(3, 6), "Peg")'}
    assert c.macro_pick.currentText() == "Peg"
    n = len(w.doc.part.solids())
    assert w.run_macro("Peg")  # (written here: no question)
    assert len(w.doc.part.solids()) == n + 1
    w.undo()  # (one undo step)
    assert len(w.doc.part.solids()) == n
    path = str(tmp_path / "pegs.rcad")
    w.doc.save(path)
    # opened again: the macro is shown before it runs, and runs only when agreed
    w._load(Document.load(path, rebuild=False), path)  # (as 📂 Open does)
    assert w.doc.macros["Peg"].startswith("add(")
    asked = []
    monkeypatch.setattr(c, "confirm", lambda name, code: asked.append(name) or False)
    before = len(w.doc.features)
    assert not w.run_macro("Peg") and asked == ["Peg"] and len(w.doc.features) == before
    monkeypatch.setattr(c, "confirm", lambda name, code: asked.append(name) or True)
    assert w.run_macro("Peg") and len(w.doc.features) == before + 1
    assert w.run_macro("Peg") and asked == ["Peg", "Peg"]  # (agreed once: not asked again)
    # changed code is asked about again; undo leaves the macros alone
    w.doc.macros["Peg"] += "\nprint('more')"
    assert w.run_macro("Peg") and asked[-1] == "Peg" and len(asked) == 3
    w.undo()
    assert "Peg" in w.doc.macros
    c.remove_macro("Peg")
    assert w.doc.macros == {} and not w.run_macro("Peg")
