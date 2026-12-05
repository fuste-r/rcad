"""Variants of a part: named sets of the variables' values, kept with the project, switched between
(one undo step, the model follows) and exported each as its own file."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Constraint, Sketch, standard_plane


def make_doc():
    """A block wall × 10 × (h · 2) mm."""
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 10, 10)
    sk.constraints += [Constraint("fixed", [0]), Constraint("expression", [0, 1], expression="wall")]
    ext = Feature("extrude", sketch_ref=0, value=8.0)
    ext.exprs = {"value": ["h * 2", "length"]}
    doc = Document([Feature("sketch", "Base", sketch=sk), ext], variables={"wall": 10.0, "h": 8.0})
    doc.follow_variables(doc.variables)
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc


def volume(wall, h):
    return wall * 10 * h * 2


def test_variants_are_kept_used_and_exported(tmp_path):
    doc = make_doc()
    doc.variants = {"small": {"wall": 10.0, "h": 5.0}, "big": {"wall": 30.0}}  # (big keeps h as it is)
    assert doc.variant_values("big") == {"wall": 30.0, "h": 8.0}
    doc.use_variant("small")
    doc.rebuild()
    assert doc.variant == "small" and doc.part.volume == pytest.approx(volume(10, 5))
    # saved and opened again
    path = str(tmp_path / "block.rcad")
    doc.save(path)
    again = Document.load(path)
    assert again.variants == doc.variants and again.variant == "small"
    assert again.part.volume == pytest.approx(volume(10, 5))
    # each as its own file, from a copy (this one stays as it is)
    out = doc.export_variants(str(tmp_path), "block", ".step")
    assert [(v, os.path.basename(p), why) for v, p, why in out] == [("small", "block-small.step", ""),
                                                                    ("big", "block-big.step", "")]
    from rcad.imports import read
    assert read(out[1][1]) and os.path.getsize(out[1][1]) > 1000
    assert doc.variant == "small" and doc.part.volume == pytest.approx(volume(10, 5))
    big = Document.from_dict(doc.to_dict(), rebuild=False)
    big.use_variant("big")
    big.rebuild(0)
    assert big.part.volume == pytest.approx(volume(30, 5))  # (h as it was: small's 5)
    # one that can't be built is said, and the others still go
    doc.variants["broken"] = {"wall": -5.0}
    out = doc.export_variants(str(tmp_path), "block", "stl", names=["broken", "big"])
    assert out[0][0] == "broken" and out[0][1] == "" and out[0][2]
    assert out[1][1].endswith("block-big.stl") and os.path.exists(out[1][1])


def test_what_a_project_file_says_is_checked():
    doc = Document()
    doc.set_variants({"a": {"x": 1, "flag": True, "s": "no"}, "": {"x": 2}, "b": "nonsense"}, "b")
    assert doc.variants == {"a": {"x": 1.0}} and doc.variant == ""
    doc.set_variants(None)
    assert doc.variants == {} and "variants" not in doc.to_dict()


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.doc = make_doc()
    win.rebuild()
    win.said = said
    return win


def test_the_variants_window_and_the_variant_list(w, tmp_path):
    tool = w.variants_tool
    assert not tool.pick.isEnabled()
    dlg = tool.show()
    assert "No variants yet" in tool.note.text()
    assert tool.add() == "Variant 1" and w.doc.variant == "Variant 1"  # the values now
    assert w.doc.variants["Variant 1"] == {"wall": 10.0, "h": 8.0}
    t = tool.table
    assert [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())] == ["Variant", "wall", "h"]
    t.item(0, 0).setText("M6")  # renamed
    assert list(w.doc.variants) == ["M6"] and w.doc.variant == "M6"
    tool.add("M8")
    t = tool.table
    t.item(1, 1).setText("20")  # the variant in use changes: the model follows
    assert w.doc.variants["M8"]["wall"] == 20.0 and w.doc.variant == "M8"
    assert w.doc.part.volume == pytest.approx(volume(20, 8)) and w.dirty
    # the list on the Variables bar switches
    assert tool.pick.isEnabled() and [tool.pick.itemText(k) for k in range(tool.pick.count())] == ["—", "M6", "M8"]
    assert tool.pick.currentText() == "M8"
    tool.pick.setCurrentIndex(1)
    tool._picked(1)
    assert w.doc.variant == "M6" and w.doc.part.volume == pytest.approx(volume(10, 8))
    w.undo()  # one undo step back to M8, and the list follows
    assert w.doc.variant == "M8" and w.doc.part.volume == pytest.approx(volume(20, 8))
    assert tool.pick.currentText() == "M8"
    # changing a variable by hand: no longer that variant
    w.set_variables({"wall": 12.0, "h": 8.0})
    assert w.doc.variant == "" and tool.pick.currentIndex() == 0
    # a cell that isn't a number changes nothing
    t = tool.table
    w.use_variant("M6")
    t = tool.table
    t.item(0, 2).setText("h")  # not a number
    assert w.doc.variants["M6"]["h"] == 8.0
    # export each, then remove one
    out = tool.export_each(str(tmp_path / "block.3mf"))
    assert [os.path.basename(p) for _v, p, _w in out] == ["block-M6.3mf", "block-M8.3mf"]
    assert "M8: block-M8.3mf" in w.said[-1]
    tool.remove("M6")
    assert list(w.doc.variants) == ["M8"] and w.doc.variant == ""
    dlg.close()
