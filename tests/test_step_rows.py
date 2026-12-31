"""The words of the History panel's rows and the Constraints list."""
import pytest
from PySide6.QtWidgets import QApplication

from rcad import step_rows
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Constraint, Sketch, standard_plane
from rcad.units import MM


def doc():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    return Document([Feature("sketch", "Base", sketch=sk), Feature("extrude", sketch_ref=0, value=10.0),
                     Feature("extrude", sketch_ref=0, value=20.0)])


def test_steps_are_told_by_name():
    d = doc()
    assert step_rows.title(d, 0, MM) == "Base"  # (not solved yet: nothing to say of it)
    d.features[0].sketch.solve()
    assert step_rows.title(d, 0, MM) == f"Base · {d.features[0].sketch.status}"
    assert step_rows.title(d, 1, MM) == "Extrude · 10 mm · from Base"
    assert step_rows.called(d, 1) == "Extrude (step 2)"  # (there are two)
    d.features[1].name = "Block"
    assert step_rows.called(d, 1) == "Block" and step_rows.called(d, 2) == "Extrude"
    assert step_rows.title(d, 1, MM) == "Block · Extrude · 10 mm · from Base"
    d.features[2] = Feature("revolve", sketch_ref=0, value=360.0)
    assert step_rows.title(d, 2, MM) == f"Revolve · 360°, {d.features[2].axis.upper()} axis · from Base"
    assert step_rows.called(d, 9) == "a missing step"


def test_no_row_shows_a_step_number_or_program_wording():
    d = doc()
    for kind in ("sweep", "loft", "pushpull", "shell", "thicken", "fillet", "chamfer", "move", "rib"):
        f = Feature(kind, sketch_ref=0, path_ref=0, value=2.0)
        d.features[2] = f
        text = step_rows.title(d, 2, MM)
        assert text and "#" not in text and "(s)" not in text and " deg" not in text, text


def test_constraints_are_named_and_a_click_lights_one_up(monkeypatch):
    QApplication.instance() or QApplication([])
    w = MainWindow()
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 30)
    w.sketch.constraints.append(Constraint("distance", [0, 1], 40.0))
    w.sketch.solve()
    w.refresh_constraints()
    rows = [w.constraints.item(k) for k in range(w.constraints.count())]
    assert rows[0].text() == "Horizontal" and rows[-1].text().endswith("· 40 mm")
    assert not any("[" in r.text() for r in rows) and not rows[0].icon().isNull()
    assert w.sketch_status.text() == "Can still move 3 ways\n4 lines"
    w._constraint_clicked(rows[1])
    assert w.view.sel_constraint == 1
    w._constraint_clicked(rows[1])  # (again: still)
    assert w.view.sel_constraint == 1
