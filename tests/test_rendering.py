"""Materials (colour, shine, see-through glass) saved with the project, the Rendered display style,
and saving the view as an image."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import display, rendering
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def two_blocks():
    a = Sketch(standard_plane("XY"))
    a.add_rect(0, 0, 10, 10)
    b = Sketch(standard_plane("XY"))
    b.add_rect(20, 0, 30, 10)
    doc = Document([Feature("sketch", sketch=a), Feature("extrude", sketch_ref=0, value=5),
                    Feature("sketch", sketch=b), Feature("extrude", sketch_ref=2, value=8, new_body=True)])
    doc.rebuild()
    return doc


def test_materials_are_saved_and_follow_their_body(tmp_path):
    doc = two_blocks()
    doc.set_look(1, material="brass")
    assert doc.body_looks() == {1: {"color": None, "alpha": 1.0, "material": "brass"}}
    doc.set_look(1, color=[0.1, 0.2, 0.3])  # a colour keeps the material
    assert doc.body_looks()[1]["material"] == "brass"
    path = str(tmp_path / "m.rcad")
    doc.save(path)
    again = Document.load(path)
    assert again.body_looks()[1]["material"] == "brass"
    doc.set_look(1, material=None, color=None)
    assert doc.body_looks() == {}


def test_shadow_matrix_drops_points_onto_the_ground():
    m = rendering.shadow_matrix(-2.0, light=(0.0, 0.0, 1.0))
    p = m @ np.array([3.0, 4.0, 10.0, 1.0])
    assert p[:3] == pytest.approx((3, 4, -2))
    m = rendering.shadow_matrix(0.0, light=(1.0, 0.0, 1.0))  # light from +x at 45°: a point 5 up lands 5 toward -x
    assert (m @ np.array([0.0, 0.0, 5.0, 1.0]))[:3] == pytest.approx((-5, 0, 0))


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    class Quiet:
        def __init__(self, *a):
            pass

        def setValue(self, *a):
            pass

        def value(self, key, default=None):
            return default
    monkeypatch.setattr(display, "QSettings", Quiet)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = two_blocks()
    win.rebuild()
    return win


def test_material_menu_colours_and_glass(w):
    w.select_bodies([1])
    labels = [t[0] for t in w.body_look_tools([1])]
    assert "✨ Material…" in labels
    w.choose_material()
    assert [a.text() for a in w.material_menu.actions()][:3] == ["Plastic", "Matte / rubber", "Brushed metal"]
    w.set_body_material("glass")
    groups = w.view.material_groups()
    assert set(groups) == {"plastic", "glass"}
    assert len(groups["glass"][0]) == 0 and len(groups["glass"][1]) > 0  # glass is see-through
    colours, opaque, see = w.view._look_arrays()
    assert len(see) == len(groups["glass"][1])
    w.set_body_material("copper")
    _c, opaque, see = w.view._look_arrays()
    tri_body = np.repeat(w.view._tri_body, 3)
    copper = w.view._look_arrays()[0][tri_body == 1][0]
    assert tuple(copper[:3]) == pytest.approx(rendering.MATERIALS["copper"][1]) and not len(see)
    w.undo()
    assert w.doc.body_looks()[1]["material"] == "glass"
    with pytest.raises(ValueError):
        w.set_body_material("unobtainium")


def test_rendered_style_and_saving_an_image(w, tmp_path, monkeypatch):
    w.display_style_actions["rendered"].trigger()
    assert w.view.style == "rendered"
    from PySide6.QtGui import QImage
    seen = {}

    def grab():
        seen["capturing"] = w.view.capturing
        img = QImage(80, 60, QImage.Format_RGB32)
        img.fill(0x336699)
        return img
    monkeypatch.setattr(w.view, "grabFramebuffer", grab)  # (no GL offscreen)
    path = str(tmp_path / "v.png")
    assert w.save_view_image(path) and os.path.getsize(path) > 0
    assert seen["capturing"] is True and w.view.capturing is False
