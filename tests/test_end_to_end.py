"""End to end: a representative project made the way a person would — draw, size with a variable,
extrude, round an edge, drill a hole, sketch text and cut it in — then saved, opened again, edited
(the variable, undo and redo), and exported to every format, with a drawing and a picture of it.
Dialogs are answered as a person would; everything else goes through the window's own tools."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rcad.kernel import Document


def px(w, p):
    return tuple(w.view.camera.project(np.array([p], float), w.view.width(), w.view.height())[0][:2])


def click(w, p, button=Qt.LeftButton, mods=Qt.NoModifier):
    w.on_click(*px(w, p), button, mods)


@pytest.fixture
def w(monkeypatch, tmp_path):
    QApplication.instance() or QApplication([])
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    win.autosaver.folder = str(tmp_path / "recovery")
    return win


def answer_save(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))


def test_a_part_from_sketch_to_exports(w, monkeypatch, tmp_path):
    # -- a variable, then a rectangle sized with it
    assert w.set_variables({"width": 60.0})
    w.new_sketch()
    w.view.camera.look_at_plane((30, 20, 0), (0, 0, 1), (1, 0, 0), 150)
    w.set_tool("rect")
    click(w, (0, 0, 0))
    click(w, (50, 40, 0))
    sk = w.sketch
    assert len(sk.lines) == 4
    w.set_tool("select")
    bottom = next(i for i, (a, b) in enumerate(sk.lines) if abs(sk.points[a][1]) < 1e-6 and abs(sk.points[b][1]) < 1e-6)
    w.view.sketch_sel = {("l", bottom)}
    w.add_constraint("distance")
    w.tool_bar.fields["value"].setText("width")
    w.tool_bar.finish()
    xs = [p[0] for p in sk.points]
    assert max(xs) - min(xs) == pytest.approx(60)
    w.finish_sketch()

    # -- extrude 10, round an edge, drill a hole
    w.extrude()
    w.tool_bar.set_values({"distance": 10.0})
    w.tool_bar.finish()
    assert w.doc.part.volume == pytest.approx(60 * 40 * 10, rel=1e-6)
    m = w.doc.mesh
    w.view.sel_edges = {next(i for i, e in enumerate(m.edges)
                             if np.allclose(np.asarray(e.polyline)[:, 2], 10) and np.allclose(np.asarray(e.polyline)[:, 1], 0))}
    w.fillet()
    w.tool_bar.set_values({"value": 3.0})
    w.tool_bar.finish()
    rounded = w.doc.part.volume
    assert rounded < 24000 and not w.doc.errors
    w.view.sel_edges = set()
    m = w.doc.mesh
    top = next(i for i, f in enumerate(m.faces) if f.normal is not None and f.normal[2] > 0.9)
    w.view.sel_faces = {top}
    w._hole_at = None
    w.hole()
    w.tool_bar.finish()
    drilled = w.doc.part.volume
    assert drilled < rounded and not w.doc.errors
    w._clear_model_selection()

    # -- text sketched on the top and cut 1 mm in
    w.view.sel_faces = {next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is not None and f.normal[2] > 0.9)}
    w._sketch_on_selected_face()
    assert w.mode == "sketch"
    w.place_sketch_text((-25.0, -15.0))
    w.tool_bar.set_values({"text": "rCad", "size": 8.0, "angle": 0.0, "font": "sans", "style": "regular"})
    w.tool_bar.finish()
    w.finish_sketch()
    w.extrude()
    w.tool_bar.set_values({"distance": -1.0})
    w.tool_bar.finish()
    lettered = w.doc.part.volume
    assert lettered < drilled and not w.doc.errors
    kinds = [f.kind for f in w.doc.features]
    assert kinds == ["sketch", "extrude", "fillet", "hole", "sketch", "extrude"]

    # -- a saved view and a drawing sheet, then save
    w.save_view("Three-quarter")
    dlg = w.open_drawing()
    dlg.section.setCurrentIndex(dlg.section.findData("front"))
    dlg.close()
    path = tmp_path / "plate.rcad"
    answer_save(monkeypatch, path)
    w.file_save()
    assert path.exists() and not w.dirty

    # -- open it again and edit: the variable, then undo and redo
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    w.file_new()
    assert w.doc.part is None or len(w.doc.features) <= 1
    w.file_open()
    assert w.path == str(path) and not w.doc.errors, w.doc.errors
    assert w.doc.part.volume == pytest.approx(lettered, rel=1e-6), [(f.kind, f.label()) for f in w.doc.features]
    assert "Three-quarter" in w.doc.views and w.doc.drawings[0]["section"] == "front"
    assert w.set_variables({"width": 80.0})
    wider = w.doc.part.volume
    assert wider > lettered + 3000 and not w.doc.errors
    w.undo()
    assert w.doc.part.volume == pytest.approx(lettered, rel=1e-6) and w.doc.variables["width"] == 60
    assert "Three-quarter" in w.doc.views and w.doc.drawings  # (not steps to undo)
    w.redo()
    assert w.doc.part.volume == pytest.approx(wider, rel=1e-6)

    # -- exports: the model, the first sketch, a drawing and a picture
    for ext in ("step", "stl", "3mf"):
        out = tmp_path / f"plate.{ext}"
        w.doc.export(str(out))
        assert out.stat().st_size > 1000, ext
    assert w.export_sketch_dxf(0, str(tmp_path / "base.dxf"))
    import ezdxf
    assert len(list(ezdxf.readfile(str(tmp_path / "base.dxf")).modelspace().query("LINE"))) == 4
    dlg = w.open_drawing()
    assert any(v.label == "Section A–A" for v in dlg.sheet.views)
    for ext in ("pdf", "svg", "dxf"):
        assert dlg.save(str(tmp_path / f"plate-drawing.{ext}"))
    dlg.close()
    assert (tmp_path / "plate-drawing.pdf").read_bytes().startswith(b"%PDF")
    monkeypatch.setattr(w.view, "grabFramebuffer", lambda: QImage(64, 48, QImage.Format_RGB32))
    assert w.save_view_image(str(tmp_path / "plate.png"))

    # -- and the saved file still opens to the same part
    w.file_save()
    again = Document.load(str(path))
    assert not again.errors and again.part.volume == pytest.approx(wider, rel=1e-6)


def test_a_saved_step_is_a_copy_not_the_step_itself():
    """Undo keeps Document.to_dict snapshots; a rebuild updates a step's picked references in place
    (a hole's edges it is measured from), which must not reach back into an older snapshot."""
    from rcad.kernel import Feature
    f = Feature("hole", hole={"size": "M3", "from": [{"edge": {"kind": "edge", "mid": [0, 0, 0]}, "dist": 5.0}]},
                ref_sigs=[{"kind": "face", "center": [0, 0, 1]}])
    d = f.to_dict()
    f.hole["from"][0]["edge"]["mid"] = [9, 9, 9]
    f.ref_sigs[0]["center"] = [7, 7, 7]
    assert d["hole"]["from"][0]["edge"]["mid"] == [0, 0, 0] and d["ref_sigs"][0]["center"] == [0, 0, 1]
