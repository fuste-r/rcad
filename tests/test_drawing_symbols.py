"""Drawings: tolerances on dimensions (± equal, deviations, limits, fits) and symbols placed by hand
(surface finish, datum letters, geometric tolerance frames), kept with the sheet and saved."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Box, Cylinder
from PySide6.QtWidgets import QApplication

from rcad import drawing


@pytest.mark.parametrize("kind, typed, want", [
    ("sym", "0.1", {"type": "sym", "up": 0.1}),
    ("sym", "±0.05", {"type": "sym", "up": 0.05}),
    ("dev", "+0.1 -0.05", {"type": "dev", "up": 0.1, "down": -0.05}),
    ("dev", "-0.05/+0.1", {"type": "dev", "up": 0.1, "down": -0.05}),  # (the larger is the upper)
    ("limits", "0 −0.2", {"type": "limits", "up": 0.0, "down": -0.2}),
    ("fit", "H7", {"type": "fit", "fit": "H7"}),
    ("fit", "H7/g6", {"type": "fit", "fit": "H7/g6"}),
    ("fit", "seven", None), ("dev", "a lot", None), ("", "0.1", None), ("sym", "", None),
])
def test_reading_a_typed_tolerance(kind, typed, want):
    assert drawing.parse_tolerance(kind, typed) == want
    if want:  # and it reads back the same
        assert drawing.parse_tolerance(*drawing.tolerance_words(want)) == want


def test_tolerance_text():
    t = drawing.tolerance_text
    assert t("25", 25, None, "mm") == "25"
    assert t("25", 25, {"type": "sym", "up": 0.1}, "mm") == "25 ±0.1"
    assert t("25", 25, {"type": "dev", "up": 0.1, "down": -0.05}, "mm") == "25 +0.1/−0.05"
    assert t("25", 25, {"type": "dev", "up": 0.0, "down": -0.05}, "mm") == "25 0/−0.05"
    assert t("Ø20", 20, {"type": "limits", "up": 0.021, "down": 0}, "mm") == "Ø20.021/20"
    assert t("Ø20", 20, {"type": "fit", "fit": "H7"}, "mm") == "Ø20 H7"
    assert t("1", 25.4, {"type": "limits", "up": 0.002, "down": -0.001}, "in") == "1.002/0.999"


def plate():
    return Box(60, 40, 10) - Cylinder(5, 10)


def test_symbols_and_toleranced_dimensions_on_a_sheet(tmp_path):
    QApplication.instance() or QApplication([])  # (PDF text needs Qt's fonts)
    part = plate()
    dims = [{"view": "front", "kind": "h", "a": [-30, -20, 5], "b": [30, -20, 5], "at": [0, -20, -12],
             "tol": {"type": "sym", "up": 0.2}},
            {"view": "top", "kind": "diameter", "a": [0, 0, 5], "r": 5.0, "at": [12, 12, 5],
             "tol": {"type": "fit", "fit": "H7"}}]
    marks = [{"view": "front", "kind": "finish", "to": [0, -20, 5], "at": [10, -20, 14], "text": "Ra 0.8"},
             {"view": "front", "kind": "datum", "to": [-30, -20, -5], "at": [-40, -20, -12], "text": "a"},
             {"view": "top", "kind": "fcf", "char": "position", "to": [5, 0, 5], "at": [20, 25, 5],
              "text": "Ø0.1 A B"}]
    sheet = drawing.make_sheet(part, names=["front", "top"], dims=dims, marks=marks, dimensions=False)
    texts = [t[2] for t in sheet.texts]
    assert "60 ±0.2" in texts and "Ø10 H7" in texts
    assert "Ra 0.8" in texts and "A" in texts  # (a datum's letter is a capital)
    assert {"⌖", "Ø0.1", "B"} <= set(texts)
    # the frame: a square for the sign, a wider cell for the tolerance, a square for each datum
    hgt = drawing.TEXT * 1.9
    boxes = [pts for pts, style in sheet.lines if len(pts) == 5 and np.allclose(pts[0], pts[-1])
             and abs((pts[2] - pts[0])[1] - hgt) < 1e-6]
    assert len(boxes) == 4
    for kind in ("svg", "pdf", "dxf"):
        path = str(tmp_path / f"s.{kind}")
        drawing.write(sheet, path)
        assert os.path.getsize(path) > 0
    assert "Ra 0.8" in open(tmp_path / "s.svg", encoding="utf-8").read()


def test_placing_a_symbol_and_a_tolerance_in_the_window():
    QApplication.instance() or QApplication([])
    from rcad import imports
    from rcad.app import MainWindow
    from rcad.drawing_dialog import sheet_settings
    from rcad.kernel import Document, Feature
    w = MainWindow()
    w.doc = Document([Feature("component", "plate", imported={"name": "plate", "format": "step", "bodies": 1,
                                                              "brep": imports.pack(plate())})])
    w.rebuild()
    dlg = w.open_drawing()
    dlg.dims.setChecked(False)
    front = next(v for v in dlg.sheet.views if v.name == "front")
    on = lambda v, p: tuple(v.paper([p], dlg.sheet.scale)[0])
    # a dimension, then its tolerance
    corners = front.corners()
    a, b = min(corners, key=lambda p: (p[0], p[1])), max(corners, key=lambda p: (p[0], -p[1]))
    dlg.start_picking("dim")
    for p in (a, b, (0, -14)):
        dlg.on_paper_click(*on(front, p))
    dlg.added.setCurrentRow(0)
    assert dlg.tol_kind.isEnabled()
    dlg.tol_kind.setCurrentIndex(dlg.tol_kind.findData("dev"))
    dlg.tol_text.setText("+0.1 -0.2")
    dlg.tol_text.editingFinished.emit()
    (dm,) = w.doc.drawings[0]["dims"]
    assert dm["tol"] == {"type": "dev", "up": 0.1, "down": -0.2}
    assert "60 +0.1/−0.2" in [t[2] for t in dlg.sheet.texts]
    assert "+0.1/−0.2" in dlg.added.item(0).text()
    dlg.tol_text.setText("lots")  # (not understood: the tolerance stays)
    dlg.tol_text.editingFinished.emit()
    assert w.doc.drawings[0]["dims"][0]["tol"]["up"] == 0.1 and "Type the tolerance" in dlg.status.text()
    # a geometric tolerance frame on the top edge
    dlg.mark_kind.setCurrentIndex(dlg.mark_kind.findText("⏥ Flatness"))
    assert dlg.mark_text.text() == "0.05 A"
    dlg.mark_text.setText("0.02")
    dlg.start_picking("mark")
    dlg.on_paper_click(*on(front, (0, 5)))
    dlg.on_paper_click(*on(front, (15, 15)))
    (mk,) = w.doc.drawings[0]["marks"]
    assert mk["kind"] == "fcf" and mk["char"] == "flatness" and mk["text"] == "0.02" and mk["view"] == "front"
    assert {"⏥", "0.02"} <= {t[2] for t in dlg.sheet.texts}
    assert dlg.added.count() == 2 and "Flatness" in dlg.added.item(1).text()
    # kept with the project (and anything not understood dropped when read back)
    kept = sheet_settings({**w.doc.drawings[0], "marks": w.doc.drawings[0]["marks"] + [{"kind": "smiley"}]}, "")
    assert len(kept["marks"]) == 1 and kept["dims"][0]["tol"]["type"] == "dev"
    assert "tol" not in sheet_settings({"dims": [{**dm, "tol": {"type": "vague"}}]}, "")["dims"][0]
    dlg.added.setCurrentRow(1)
    assert not dlg.tol_kind.isEnabled()  # (a symbol has no tolerance)
    dlg.remove_added()
    assert w.doc.drawings[0]["marks"] == []
    dlg.close()
