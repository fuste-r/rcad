import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog, QMessageBox

from rcad import refs
from rcad.kernel import Document, Feature
from rcad.worker import Builder, apply_result

from test_bodies import _height, _select_body, _solid, _two_blocks, _window

RED = [1.0, 0.0, 0.0]


def body(doc, x):
    """Index of the body around x."""
    s = _solid(doc, x)
    return next(i for i, t in enumerate(doc.part.solids()) if t.wrapped.IsSame(s.wrapped))


def test_a_colour_stays_on_its_body_as_the_model_changes(tmp_path):
    doc = _two_blocks()
    doc.features[0].sketch.points[5][0] = doc.features[0].sketch.points[6][0] = 70  # 30 wide: not a twin
    doc.rebuild(0)
    doc.set_look(body(doc, 50), color=RED)
    assert doc.body_looks() == {body(doc, 50): {"color": RED, "alpha": 1.0}}
    _height(doc, 25)  # both grow: still the right-hand one
    assert doc.body_looks() == {body(doc, 50): {"color": RED, "alpha": 1.0}}
    doc.features.append(Feature("move", offset=(0, 100, 0), ref_sigs=[refs.body_signature(_solid(doc, 50))]))
    doc.rebuild()  # moved far off: found again by its volume
    moved = next(i for i, s in enumerate(doc.part.solids()) if s.center().Y > 50)
    assert doc.body_looks() == {moved: {"color": RED, "alpha": 1.0}}
    p = tmp_path / "c.rcad"
    doc.save(str(p))
    loaded = Document.load(str(p))
    assert loaded.body_looks() == {moved: {"color": RED, "alpha": 1.0}}
    again = Document.from_dict(doc.to_dict(), rebuild=False)
    apply_result(again, Builder().rebuild(again.to_dict()))  # built in the worker: the same
    assert again.body_looks() == {moved: {"color": RED, "alpha": 1.0}}


def test_see_through_and_back_to_the_default():
    doc = _two_blocks()
    b = body(doc, 10)
    doc.set_look(b, alpha=0.35)
    doc.set_look(b, color=RED)  # keeps the see-through
    assert doc.body_looks() == {b: {"color": RED, "alpha": 0.35}}
    doc.set_look(b, color=None, alpha=1.0)
    assert doc.looks == [] and doc.body_looks() == {} and "looks" not in doc.to_dict()


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *a, **k: QColor(255, 0, 0))
    return _window()


def more(w):
    return [a.text() for a in w.quick.more_menu.actions()]


def test_colour_a_body_from_its_menu_and_undo_it(win):
    w = win
    _select_body(w, 50)
    assert more(w) == ["⚙ Joint", "⫽ Split", "🎨 Colour…", "✨ Material…", "⚖ Mass…", "◐ See-through",
                       "◎ Isolate"]  # (two bodies)
    w.colour_bodies()
    b = body(w.doc, 50)
    assert w.doc.body_looks() == {b: {"color": RED, "alpha": 1.0}} and w.dirty
    colours, opaque, see = w.view._look_arrays()
    on = np.repeat(w.view._tri_body == b, 3)
    assert np.allclose(colours[on, :3], RED) and not np.allclose(colours[~on, :3], RED)
    assert more(w)[-1] == "↺ Default look"
    w.toggle_see_through()
    _, opaque, see = w.view._look_arrays()
    assert len(see) == on.sum() and len(opaque) == (~on).sum()
    assert "● Opaque" in more(w)
    w.undo()
    w.undo()
    assert w.doc.body_looks() == {}


def test_isolate_hides_the_other_bodies_until_esc(win):
    w = win
    _select_body(w, 10)
    w.isolate_bodies()
    shown = body(w.doc, 10)
    assert w.view.hidden_bodies == {body(w.doc, 50)}
    assert "◎ Show all" in more(w)
    m = w.doc.mesh
    other = next(f for f, bb in enumerate(m.face_body) if bb != shown)
    x, y = w.view.camera.project(np.array([m.face_point(other)]), w.view.width(), w.view.height())[0]
    assert w.view.pick_face(x, y) is None or m.face_body[w.view.pick_face(x, y)] == shown  # it can't be picked
    _height(w.doc, 15)
    w.rebuild()  # isolating carries on through a rebuild
    assert w.view.hidden_bodies == {body(w.doc, 50)}
    _select_body(w, 10)
    w.cancel()  # Esc: first the selection goes
    assert w.view.hidden_bodies and not w.view.sel_faces
    w.cancel()  # then every body shows again
    assert w.isolated is None and w.view.hidden_bodies == set()
