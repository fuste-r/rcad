"""Sketch text: letters as outlines that make regions (holes kept), placed with the Text tool and
edited in the settings bar; moved, patterned, deleted, saved and extruded like other geometry."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane, text_outline
from rcad.sketch_transform import circular_pattern, transform


def text_sketch(text="Ob", size=10.0, **kw):
    sk = Sketch(standard_plane("XY"))
    p = sk.add_point(5, 5)
    sk.add_text(p, text, size, **kw)
    sk.solve()
    return sk


def test_letters_make_regions_with_their_holes():
    sk = text_sketch("Ob")
    assert len(sk.regions()) == 4  # O and its inside, b and its inside
    assert len(sk.filled_regions()) == 2  # the insides are holes
    solid = sk.solid(2)
    area = sum(f.area for f in text_outline("Ob", 10))
    assert solid.volume == pytest.approx(2 * area, rel=1e-6)
    u0, v0, u1, v1 = sk.text_box(0)
    assert u0 == pytest.approx(5, abs=1.0) and v0 == pytest.approx(5, abs=0.3)  # the baseline starts at the anchor


def test_size_angle_font_and_style_change_the_letters():
    plain = sum(f.area for f in text_outline("H", 10))
    assert sum(f.area for f in text_outline("H", 20)) == pytest.approx(4 * plain, rel=1e-6)
    assert sum(f.area for f in text_outline("H", 10, style="bold")) > plain
    assert sum(f.area for f in text_outline("H", 10, font="serif")) != pytest.approx(plain)
    sk = text_sketch("I", angle=90)
    u0, v0, u1, v1 = sk.text_box(0)
    assert u1 - u0 > v1 - v0 and u1 == pytest.approx(5, abs=0.1)  # laid over to the left of its anchor
    assert text_outline("   ", 10) == []


def test_construction_text_makes_no_regions_and_round_trips():
    sk = text_sketch("A")
    sk.set_construction([("t", 0)], True)
    assert sk.regions() == []
    again = Sketch.from_dict(sk.to_dict())
    assert again.texts == sk.texts and ("t", 0) in again.construction


def test_move_turn_pattern_and_delete():
    sk = text_sketch("A", 5)
    transform(sk, [("t", 0)], dx=10, angle=30, scale=2)
    t = sk.texts[0]
    assert t["size"] == pytest.approx(10) and t["angle"] == pytest.approx(30)
    assert sk.points[t["at"]] == pytest.approx([15, 5])
    c = sk.add_point(0, 0)
    circular_pattern(sk, [("t", 0)], 4, 360, centre=c)
    assert len(sk.texts) == 4 and [x["angle"] for x in sk.texts] == pytest.approx([30, 120, -150, -60])
    assert sk.solve()
    sk.delete("p", sk.texts[1]["at"])  # its anchor point takes the text with it
    assert len(sk.texts) == 3


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    from rcad.sketch_text import SketchTextMixin
    monkeypatch.setattr(SketchTextMixin, "last_text", {"text": "Text", "size": 10.0, "angle": 0.0, "font": "sans",
                                                       "style": "regular"})  # (other tests' text is remembered)
    win = MainWindow()
    win.view.resize(1000, 700)
    win.new_sketch()
    win.view.camera.look_at_plane((20, 5, 0), (0, 0, 1), (1, 0, 0), 120)
    return win


def _px(w, uv):
    return tuple(w.view.camera.project(np.array([[uv[0], uv[1], 0]], float), w.view.width(), w.view.height())[0][:2])


def test_text_tool_places_previews_and_edits(w):
    w.set_tool("text")
    w.on_click(*_px(w, (0, 0)), Qt.LeftButton, Qt.NoModifier)
    bar = w.tool_bar
    assert bar.active and bar.values()["text"] == "Text"
    bar.set_values({"text": "rCad", "size": 12.0, "style": "bold"})
    sk = w.sketch
    assert sk.texts[0]["text"] == "rCad" and sk.texts[0]["style"] == "bold" and sk.regions()
    bar.set_values({"text": "  "})
    assert "Type" in bar.error_label.text() and not bar.tick.isEnabled()
    bar.set_values({"text": "rCad"})
    bar.finish()
    assert not bar.active and len(sk.texts) == 1
    w.set_tool("select")
    box = sk.text_box(0)
    middle = _px(w, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    assert w.view.pick_sketch(*middle) == ("t", 0)
    w.on_double_click(*middle, Qt.NoModifier)  # edit again; Esc puts it back
    assert bar.active
    bar.set_values({"text": "XYZ"})
    assert sk.texts[0]["text"] == "XYZ"
    bar.cancel()
    assert w.sketch.texts[0]["text"] == "rCad"
    w.undo_sketch()  # the placing was one step
    assert w.sketch.texts == []


def test_extruded_text_and_saved(w, tmp_path):
    w.set_tool("text")
    w.on_click(*_px(w, (0, 0)), Qt.LeftButton, Qt.NoModifier)
    w.tool_bar.set_values({"text": "Hi", "size": 10.0, "angle": 0.0, "font": "sans", "style": "regular"})
    w.tool_bar.finish()
    w.finish_sketch()
    w.extrude()
    w.tool_bar.finish()
    assert not w.doc.errors and w.doc.part is not None
    area = sum(f.area for f in text_outline("Hi", 10))
    vol = w.doc.part.volume
    assert vol == pytest.approx(area * w.doc.features[-1].value, rel=1e-6)
    path = str(tmp_path / "t.rcad")
    w.doc.save(path)
    again = Document.load(path)
    assert again.part.volume == pytest.approx(vol)


def test_text_goes_to_dxf_as_outlines(tmp_path):
    from rcad import dxf
    import ezdxf
    sk = text_sketch("Ob")
    counts = dxf.write(sk, str(tmp_path / "t.dxf"))
    assert counts["texts"] == 1
    polys = list(ezdxf.readfile(str(tmp_path / "t.dxf")).modelspace().query("LWPOLYLINE"))
    assert len(polys) >= 4  # each letter's outline and each hole
