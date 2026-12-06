"""Mass properties: a body's mass from its material's density (or one of its own), the centre of
gravity and moments of inertia of several bodies together, the selection tag and the ⚖ Mass window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Box, Pos
from PySide6.QtWidgets import QApplication

from rcad import imports, mass
from rcad.kernel import Document, Feature
from rcad.units import UNITS


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def two_blocks():
    """A 10 mm steel-sized cube at x = -10 and one at x = +10 (each 1000 mm³)."""
    doc = Document([comp("left", Pos(-10, 0, 0) * Box(10, 10, 10)), comp("right", Pos(10, 0, 0) * Box(10, 10, 10))])
    doc.rebuild()
    assert not doc.errors
    return doc


def test_one_body_by_hand():
    p = mass.body(Box(10, 20, 30), 1.0)  # 6000 mm³ at 1 g/cm³: 6 g
    assert p.volume == pytest.approx(6000) and p.mass == pytest.approx(6.0)
    assert np.allclose(p.centre, 0, atol=1e-9)
    # a box's moments about its middle: m (b² + c²) / 12
    assert np.allclose(np.diag(p.inertia), [6 * (400 + 900) / 12, 6 * (100 + 900) / 12, 6 * (100 + 400) / 12])


def test_bodies_together_move_their_moments_to_the_shared_centre():
    a, b = mass.body(Pos(-10, 0, 0) * Box(10, 10, 10), 7.85), mass.body(Pos(10, 0, 0) * Box(10, 10, 10), 2.70)
    t = mass.together([a, b])
    assert t.mass == pytest.approx(7.85 + 2.70)
    assert t.centre[0] == pytest.approx((7.85 * -10 + 2.70 * 10) / (7.85 + 2.70))
    d = np.array([10.0, 0, 0]) - t.centre  # (b's offset from the shared centre)
    iyy = a.inertia[1, 1] + b.inertia[1, 1] + a.mass * (t.centre[0] + 10) ** 2 + b.mass * d[0] ** 2
    assert t.inertia[1, 1] == pytest.approx(iyy)
    assert t.inertia[0, 0] == pytest.approx(a.inertia[0, 0] + b.inertia[0, 0])  # (along X: no change)
    assert mass.together([]) is None


def test_density_comes_from_the_material_or_the_body_and_is_kept_with_the_project(tmp_path):
    doc = two_blocks()
    assert mass.density(None) == mass.DENSITY["plastic"]
    doc.set_look(0, material="steel")
    doc.set_look(1, density=2.0)
    looks = doc.body_looks()
    assert mass.density(looks[0]) == 7.85 and mass.density(looks[1]) == 2.0
    assert mass.material_name(looks[1]) == "Plastic (2 g/cm³)"
    each, total = mass.of_bodies(doc.part.solids(), looks)
    assert [round(p.mass, 6) for _b, p in each] == [7.85, 2.0]
    path = str(tmp_path / "m.rcad")
    doc.save(path)
    again = Document.load(path).body_looks()
    assert again[1]["density"] == 2.0 and again[0]["material"] == "steel"
    doc.set_look(1, density=None)
    assert "density" not in doc.body_looks().get(1, {})


def test_words_in_millimetres_and_inches():
    mm, inch = UNITS["mm"], UNITS["in"]
    assert mass.fmt_mass(12.345, mm) == "12.35 g" and mass.fmt_mass(2500, mm) == "2.5 kg"
    assert mass.fmt_mass(453.59237, inch) == "1 lb"
    assert mass.fmt_inertia(1000.0, mm) == "1 kg·mm²"
    assert mass.fmt_point([0, -0.0001, 2.5], mm) == "X 0 · Y 0 · Z 2.5 mm"


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = two_blocks()
    win.rebuild()
    return win


def test_the_selection_tag_and_the_mass_window(w):
    w.select_bodies([0])
    w.set_body_material("aluminium")
    assert "Mass 2.7 g" in w.sel_tag.text()
    dlg = w.mass_properties()
    assert dlg is not None and dlg.isVisible()
    t = w.mass_tool.table
    assert t.rowCount() == 2
    assert [t.item(r, 4).text() for r in range(2)] == ["2.7 g", "1.05 g"]
    assert t.item(0, 1).text() == "Aluminium"
    assert "The 1 selected body" in w.mass_tool.total.text() and "Mass 2.7 g" in w.mass_tool.total.text()
    w._clear_model_selection()
    w._refresh_tag()
    assert "All 2 bodies together" in w.mass_tool.total.text() and "Mass 3.75 g" in w.mass_tool.total.text()
    # a density typed in the table: kept, undone like any change
    t.item(1, 2).setText("8")
    assert w.doc.body_looks()[1]["density"] == 8.0 and w.dirty
    assert t.item(1, 4).text() == "8 g"
    w.undo()
    w.mass_tool.refresh()
    assert w.mass_tool.table.item(1, 4).text() == "1.05 g"
    t = w.mass_tool.table
    t.item(1, 2).setText("heavy")  # (not a number: nothing changes)
    assert "density" not in w.doc.body_looks().get(1, {})
    assert t.item(1, 2).text() == "1.05"


def test_the_centre_of_gravity_mark_and_the_parts_list_as_csv(w, tmp_path):
    import csv
    w.select_bodies([0])
    w.set_body_material("steel")
    w._clear_model_selection()
    w._refresh_tag()
    w.mass_properties()
    tool = w.mass_tool
    assert w.view.cog is None
    tool.show_cog.setChecked(True)  # all of them: nearer the steel one
    expect_x = (7.85 * -10 + 1.05 * 10) / (7.85 + 1.05)
    assert w.view.cog is not None and w.view.cog[0] == pytest.approx(expect_x)
    w.select_bodies([1])
    w._refresh_tag()
    assert w.view.cog[0] == pytest.approx(10)  # the selected one's
    path = tool.export_csv(str(tmp_path / "parts.csv"))
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:4] == ["Item", "Name", "Quantity", "Material"] and rows[0][6] == "Mass each (g)"
    assert [r[3] for r in rows[1:3]] == ["Polished steel", "Plastic"]
    assert rows[1][6] == "7.85" and rows[2][5] == "1000"
    assert rows[-1][1] == "Total" and float(rows[-1][7]) == pytest.approx(8.9)
    tool.dialog.close()
    assert w.view.cog is None  # (closing the window takes the mark away)


def test_alike_bodies_are_one_line_of_the_csv(tmp_path):
    import csv
    from rcad.mass_dialog import bill_of_materials, write_csv
    doc = Document([comp("pin", Pos(-10, 0, 0) * Box(2, 2, 8)), comp("pin", Pos(10, 0, 0) * Box(2, 2, 8)),
                    comp("plate", Box(30, 10, 2))])
    doc.rebuild()
    items = bill_of_materials(doc, UNITS["in"])
    assert [(p["qty"], round(p["volume"])) for p in items] == [(2, 32), (1, 600)]
    write_csv(str(tmp_path / "b.csv"), items, UNITS["in"])
    with open(tmp_path / "b.csv", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][5] == "Volume each (in³)" and rows[0][7] == "Mass (lb)" and rows[-1][2] == "3"
