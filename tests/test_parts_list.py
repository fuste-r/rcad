"""Parts lists on drawing sheets: alike bodies counted as one item, the table above the title block,
a numbered balloon for each item on the 3D view, kept with the sheet, and drawn exploded too."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Pos
from PySide6.QtWidgets import QApplication

from rcad import drawing, imports
from rcad.kernel import Document, Feature

A = (Align.CENTER, Align.CENTER, Align.MIN)


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def plate_with_pins():
    """A plate and two alike pins standing on it."""
    doc = Document([comp("plate", Box(60, 30, 5, align=A)),
                    comp("pin", Pos(-15, 0, 5) * Cylinder(3, 20, align=A)),
                    comp("pin", Pos(15, 0, 5) * Cylinder(3, 20, align=A))])
    doc.rebuild()
    assert not doc.errors and len(doc.part.solids()) == 3
    return doc


def test_alike_bodies_are_one_item_with_a_quantity():
    doc = plate_with_pins()
    solids = doc.part.solids()
    bodies = [{"name": n, "material": m, "mass": "1 g", "solid": s}
              for n, m, s in zip(["Plate", "Pin 1", "Pin 2"], ["Steel", "Brass", "Brass"], solids)]
    items = drawing.parts_list(bodies)
    assert [(p["item"], p["name"], p["qty"], p["material"]) for p in items] == [(1, "Plate", 1, "Steel"),
                                                                                (2, "Pin", 2, "Brass")]
    assert len(items[1]["centres"]) == 2
    bodies[2]["material"] = "Steel"  # another material: another item
    assert [p["qty"] for p in drawing.parts_list(bodies)] == [1, 1, 1]


def table_texts(sheet):
    return [t[2] for t in sheet.texts]


def test_the_table_and_balloons_on_a_sheet():
    doc = plate_with_pins()
    solids = doc.part.solids()
    bodies = [{"name": n, "material": "Plastic", "mass": "1 g", "solid": s}
              for n, s in zip(["Plate", "Pin 1", "Pin 2"], solids)]
    parts = drawing.parts_list(bodies)
    plain = drawing.make_sheet(doc.part, paper="A3")
    sheet = drawing.make_sheet(doc.part, paper="A3", parts=parts)
    words = table_texts(sheet)
    for head in ("ITEM", "NAME", "QTY", "MATERIAL", "MASS", "Plate", "Pin"):
        assert head in words
    assert words.count("2") >= 2  # the pin's item number (table and balloon) and its quantity
    # the views sit above the table: their lowest line is higher than without one
    low = min(float(p[:, 1].min()) for p, style in sheet.lines if style == "visible")
    low_plain = min(float(p[:, 1].min()) for p, style in plain.lines if style == "visible")
    top_of_table = drawing.MARGIN + drawing.TITLE_H + drawing.PART_ROW * (len(parts) + 1)
    assert low > top_of_table and low >= low_plain - 1e-6
    # a balloon for each item, by the 3D view, with a leader ending on its body
    iso = next(v for v in sheet.views if v.name == "iso")
    for p in parts:
        tip = iso.paper([iso.to_view(drawing.balloon_point(iso, p))], sheet.scale)[0]
        assert any(len(a) == 3 and np.allclose(a[0], tip) for a in sheet.arrows)
    balloons = [t for t in sheet.texts if t[3] == 3.5 and t[2] in ("1", "2")]
    assert len(balloons) == 2
    (xa, ya), (xb, yb) = [(t[0], t[1]) for t in balloons]
    assert np.hypot(xa - xb, ya - yb) > 2 * drawing.BALLOON_R  # (not on top of each other)
    # and saved as SVG with it
    assert "QTY" in drawing.to_svg(sheet)


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    return win


def test_the_drawing_window_keeps_a_parts_list_with_the_sheet(w):
    w.doc = plate_with_pins()
    w.rebuild()
    for f in w.doc.features:  # (named after their components, as ⊕ Component… does)
        w.assembly._name_component_bodies(f)
    assert [n for _b, n in w.body_names()] == ["plate", "pin", "pin"]
    w.select_bodies([1, 2])
    w.set_body_material("brass")
    dlg = w.open_drawing()
    assert not dlg.parts_box.isChecked() and "QTY" not in table_texts(dlg.sheet)
    dlg.parts_box.setChecked(True)
    assert w.doc.drawings[0]["parts_list"] is True and w.dirty
    words = table_texts(dlg.sheet)
    assert "QTY" in words and "pin" in words and "Brass" in words
    pin = 3 ** 2 * np.pi * 20 * 8.5 / 1000  # g, each
    assert f"{pin:.4g} g" in words
    dlg.close()
    # exploded: the balloons follow the bodies where the exploded view has them
    w.explode()
    w.tool_bar.set_values({"spread": 1.0, "along": "z"})
    w.tool_bar.finish()
    dlg = w.open_drawing()
    assert dlg.parts_box.isChecked()
    dlg.exploded.setChecked(True)
    parts = dlg.parts()
    pin_z = [c[2] for c in parts[1]["centres"]]
    assert max(pin_z) > 15 + 10  # (moved up from where they stand)
    dlg.close()
