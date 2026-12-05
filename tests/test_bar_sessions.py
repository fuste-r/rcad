"""Sweep, loft and sketch expressions in the settings bar (no dialogs): each previews as it
changes, ✓ keeps it, ✕ puts it back; long lists of choices are picked from a menu."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Feature
from rcad.sketch import Sketch, SketchPlane, standard_plane


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    profile = Sketch(standard_plane("XY"))
    profile.add_rect(0, 0, 10, 4)
    short, long_ = Sketch(standard_plane("XZ")), Sketch(standard_plane("XZ"))
    short.points, long_.points = [[0, 0], [0, 20]], [[0, 0], [0, 30]]
    short.add_line(0, 1)
    long_.add_line(0, 1)
    sections = []
    for z, half in ((0, 5), (10, 10), (20, 5)):
        sk = Sketch(SketchPlane((0, 0, z), (1, 0, 0), (0, 0, 1)))
        sk.add_rect(-half, -half, half, half)
        sections.append(sk)
    win.doc.features = [Feature("sketch", "Profile", sketch=profile), Feature("sketch", "Short", sketch=short),
                        Feature("sketch", "Long", sketch=long_)] + [
        Feature("sketch", f"S{k}", sketch=sk) for k, sk in enumerate(sections)]
    win.doc.rebuild()
    win.refresh()
    return win


def test_sweep_path_choice_previews_and_edits(w):
    w.features.setCurrentRow(0)
    w.sweep()
    bar = w.tool_bar
    assert bar.choices["path"][1].menu  # several paths: a menu to pick from
    assert w.doc.part.volume == pytest.approx(800, rel=1e-6)
    bar.set_values({"path": "2"})  # along the longer one
    assert w.doc.part.volume == pytest.approx(1200, rel=1e-6)
    bar.finish()
    f = w.doc.features[-1]
    assert (f.kind, f.path_ref) == ("sweep", 2)
    w.edit_feature(w.features.item(w._row_of(len(w.doc.features) - 1)))
    bar.set_values({"path": "1"})
    assert w.doc.part.volume == pytest.approx(800, rel=1e-6)
    bar.cancel()  # put back
    assert f.path_ref == 2 and w.doc.part.volume == pytest.approx(1200, rel=1e-6)


def test_loft_sections_in_order(w):
    w.loft()
    bar = w.tool_bar
    two = w.doc.part.volume
    assert bar.values()["s0"] == "0" and bar.values()["s1"] == "4"  # (the profile, and the first section above it)
    bar.set_values({"s0": "3", "s1": "4", "s2": "5"})  # three squares: up and back in
    f = w.doc.features[-1]
    assert f.section_refs == [3, 4, 5] and not w.doc.errors and w.doc.part.volume != pytest.approx(two)
    bar.set_values({"s1": "3", "s2": "none"})  # the same one twice: not enough
    assert "two different" in bar.error_label.text() and not bar.tick.isEnabled()
    bar.set_values({"s1": "5"})
    bar.finish()
    assert w.doc.features[-1].section_refs == [3, 5]
    assert w.doc.part.volume == pytest.approx(20 * 100, rel=1e-6)  # a straight 10 x 10 prism


def test_expression_edit_in_the_bar(w):
    w.doc.variables = {"a": 5.0}
    w.enter_sketch(1)
    w.view.sketch_sel = {("p", 0), ("p", 1)}
    w.add_constraint("expression")
    bar = w.tool_bar
    bar.set_values({"expr": "a * 3"})
    sk = w.sketch
    bar.finish()
    c = sk.constraints[-1]
    assert c.expression == "a * 3"
    import math
    assert math.dist(*sk.points[:2]) == pytest.approx(15)
    w.edit_dimension(len(sk.constraints) - 1)
    assert bar.values()["expr"] == "a * 3"
    bar.set_values({"expr": ""})
    assert "Type" in bar.error_label.text()
    bar.cancel()
    assert c.expression == "a * 3" and math.dist(*sk.points[:2]) == pytest.approx(15)
