"""Reference images: a picture on the sketch plane to trace over, never geometry; placed, sized
(also from two points of known distance), turned, moved by its frame, removed, and saved."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import reference_images
from rcad.kernel import Document
from rcad.sketch import Sketch, standard_plane


@pytest.fixture
def picture(tmp_path):
    QApplication.instance() or QApplication([])
    img = QImage(400, 200, QImage.Format_RGB32)
    img.fill(QColor(200, 30, 30))
    path = str(tmp_path / "ref.png")
    img.save(path)
    return path


def test_load_and_corners(picture, tmp_path):
    im = reference_images.load(picture)
    assert im["px"] == [400, 200] and im["name"] == "ref.png"
    sk = Sketch(standard_plane("XY"))
    sk.images.append({**im, "u": 10, "v": 5, "width": 40, "angle": 90})
    corners = sk.image_corners(0)  # 40 x 20, stood on end about (10, 5)
    assert corners[0] == pytest.approx((20, -15)) and corners[2] == pytest.approx((0, 25))
    pixels, w, h = reference_images.rgba(sk.images[0])
    assert (w, h) == (400, 200) and tuple(pixels[0, 0]) == (200, 30, 30, 255)
    again = Sketch.from_dict(sk.to_dict())
    assert again.images == sk.images and again.regions() == []  # never geometry
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a picture")
    with pytest.raises(ValueError):
        reference_images.load(str(bad))


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.new_sketch()
    win.view.camera.look_at_plane((0, 0, 0), (0, 0, 1), (1, 0, 0), 200)
    return win


def _px(w, uv):
    return tuple(w.view.camera.project(np.array([[uv[0], uv[1], 0]], float), w.view.width(), w.view.height())[0][:2])


def test_place_set_up_and_undo(w, picture):
    w.add_reference_image(picture)
    bar, sk = w.tool_bar, w.sketch
    assert bar.active and len(sk.images) == 1
    im = sk.images[0]
    assert im["u"] == pytest.approx(0, abs=1e-6) and im["width"] > 10  # across the middle of the view
    bar.set_values({"width": 80.0, "angle": 0.0, "u": 10.0, "v": 0.0, "opacity": 0.4})
    bar.finish()
    assert (im["width"], im["u"], im["opacity"]) == (80, 10, 0.4)
    assert sk.image_corners(0)[2] == pytest.approx((50, 20))
    w.undo_sketch()
    assert w.sketch.images == []
    w.redo_sketch()
    assert len(w.sketch.images) == 1


def test_frame_picks_drags_edits_and_deletes(w, picture):
    w.add_reference_image(picture)
    w.tool_bar.set_values({"width": 80.0, "angle": 0.0, "u": 0.0, "v": 0.0})
    w.tool_bar.finish()
    v = w.view
    assert v.pick_sketch(*_px(w, (40, 0))) == ("i", 0)  # its right side
    assert v.pick_sketch(*_px(w, (0, 0))) is None  # inside is left free (regions, empty space)
    w.on_sketch_mouse("press", *_px(w, (40, 0)))  # drag the frame 10 mm up
    w.on_sketch_mouse("move", *_px(w, (40, 10)))
    w.on_sketch_mouse("release", *_px(w, (40, 10)))
    assert (w.sketch.images[0]["u"], w.sketch.images[0]["v"]) == pytest.approx((0, 10), abs=1e-6)
    w.on_double_click(*_px(w, (40, 10)), Qt.NoModifier)
    assert w.tool_bar.active and w.tool_bar.values()["width"] == pytest.approx(80)
    w.tool_bar.cancel()
    v.sketch_sel = {("i", 0)}
    w.delete_selection()
    assert w.sketch.images == []


def test_scale_from_two_points(w, picture):
    w.add_reference_image(picture)
    w.tool_bar.set_values({"width": 80.0, "angle": 0.0, "u": 0.0, "v": 0.0})
    w.tool_bar.finish()
    w.scale_reference_image(0)
    w.on_click(*_px(w, (-20, 0)), Qt.LeftButton, Qt.NoModifier)
    w.on_click(*_px(w, (20, 0)), Qt.LeftButton, Qt.NoModifier)  # 40 mm on the picture now…
    bar = w.tool_bar
    assert bar.active and bar.values()["distance"] == pytest.approx(40, abs=0.5)
    bar.set_values({"distance": 100.0})  # …is really 100 mm
    bar.finish()
    im = w.sketch.images[0]
    f = 100 / math.dist(*[w.view.sketch_uv(*_px(w, p)) for p in ((-20, 0), (20, 0))])
    assert im["width"] == pytest.approx(80 * f, rel=1e-6)
    assert im["u"] == pytest.approx(-20 + 20 * f, abs=0.5)  # grown about the first point
    assert not w.sketch.lines  # the clicks drew nothing


def test_saved_with_the_project(w, picture, tmp_path):
    w.add_reference_image(picture)
    w.tool_bar.finish()
    w.finish_sketch()
    path = str(tmp_path / "p.rcad")
    w.doc.save(path)
    again = Document.load(path)
    assert again.features[0].sketch.images[0]["data"] == w.doc.features[0].sketch.images[0]["data"]
