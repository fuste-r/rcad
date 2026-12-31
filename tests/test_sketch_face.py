"""Sketches drawn on a face go where it goes (see sketch_face)."""
import pytest
from build123d import Box, Pos
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import refs, sketch_face
from rcad.history_panel import FOLLOW_FACE, LEAVE_FACE
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, SketchPlane, standard_plane
from rcad.worker import Builder, apply_result


def on_top(doc, *, where=(20.0, 15.0)):
    """Sketch a 4 x 4 square on the top face over `where`, and raise it by 3."""
    part = doc.part
    top = max(part.faces(), key=lambda f: (f.center().Z, f.area))
    c = top.center()
    sk = Sketch(SketchPlane((c.X, c.Y, c.Z), (1, 0, 0), (0, 0, 1)))
    u, v = where[0] - c.X, where[1] - c.Y
    sk.add_rect(u - 2, v - 2, u + 2, v + 2)
    i = doc.add(Feature("sketch", "On top", sketch=sk, ref_sigs=[sketch_face.signature(part, top)]))
    doc.add(Feature("extrude", sketch_ref=i, value=3.0))
    doc.rebuild()
    assert not doc.errors
    return i


def block(w=40.0, d=30.0, h=10.0, at=(0.0, 0.0)):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(at[0], at[1], at[0] + w, at[1] + d)
    doc = Document([Feature("sketch", "Base", sketch=sk), Feature("extrude", sketch_ref=0, value=h)])
    doc.rebuild()
    return doc


def resize(doc, w=40.0, d=30.0, at=(0.0, 0.0)):
    sk = doc.features[0].sketch
    sk.points[:4] = [[at[0], at[1]], [at[0] + w, at[1]], [at[0] + w, at[1] + d], [at[0], at[1] + d]]
    sk.version += 1


def boss(doc):
    """The raised square's (x, y, z) middle on top."""
    c = max(doc.part.faces(), key=lambda f: f.center().Z).center()
    return round(c.X, 6), round(c.Y, 6), round(c.Z, 6)


def test_up_and_down_with_the_face_and_back():
    doc = block()
    on_top(doc)
    for h in (25.0, 6.0, 10.0):
        doc.features[1].value = h
        doc.features[1].version += 1
        doc.rebuild()
        assert not doc.errors and boss(doc) == (20, 15, h + 3)


def test_a_face_that_only_grows_leaves_the_sketch_where_it_is_across():
    doc = block()
    on_top(doc)
    resize(doc, w=70)
    doc.rebuild()
    assert not doc.errors and boss(doc) == (20, 15, 13)


def test_a_face_that_moves_takes_it_along():
    doc = block()
    on_top(doc)
    resize(doc, at=(12, -5))
    doc.rebuild()
    assert not doc.errors and boss(doc) == (32, 10, 13)
    resize(doc)
    doc.rebuild()
    assert boss(doc) == (20, 15, 13)


def test_sketches_without_a_face_stay():
    doc = block()
    i = on_top(doc)
    doc.features[i].ref_sigs = []
    doc.features[1].value = 8.0
    doc.features[1].version += 1
    doc.rebuild()
    assert doc.features[i].sketch.plane.origin[2] == pytest.approx(10)


def test_kept_in_the_file_and_followed_by_the_rebuild_process():
    doc = block()
    i = on_top(doc)
    again = Document.from_dict(doc.to_dict())
    assert again.features[i].ref_sigs
    b = Builder()
    b.rebuild(again.to_dict())
    before = again.to_dict()
    again.features[1].value = 20.0
    apply_result(again, b.rebuild(again.to_dict()))
    assert not again.errors and boss(again) == (20, 15, 23)
    assert again.features[i].sketch.plane.origin[2] == pytest.approx(20)
    assert again.features[i].ref_sigs[0]["center"][2] == pytest.approx(20)
    # sent once more as it was before that answer: the sketch comes from the cache, a changed step after it doesn't
    stale = Document.from_dict(before)
    stale.features[1].value = 20.0
    stale.features[i + 1].value = 4.0
    apply_result(stale, b.rebuild(stale.to_dict()))
    assert not stale.errors and boss(stale) == (20, 15, 24)


def test_a_face_that_is_gone_says_so():
    doc = block()
    i = on_top(doc)
    plane, sig = doc.features[i].sketch.plane, doc.features[i].ref_sigs[0]
    with pytest.raises(ValueError, match="Stay where it is"):
        sketch_face.follow(plane, sig, Pos(500, 500, 0) * Box(3, 2, 1))
    with pytest.raises(ValueError, match="no model before it"):
        sketch_face.follow(plane, sig, None)


def test_the_face_under_a_sketch():
    part = Pos(20, 15, 5) * Box(40, 30, 10)
    sk = Sketch(SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(5, 5, 9, 9)
    assert refs.resolve_face(refs.Topology(part), sketch_face.face_under(part, sk)).center().Z == pytest.approx(10)
    sk.plane = SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, -1))  # looking into it
    assert sketch_face.face_under(part, sk) is None
    sk.plane = SketchPlane((0, 0, 11), (1, 0, 0), (0, 0, 1))
    assert sketch_face.face_under(part, sk) is None and sketch_face.face_under(None, sk) is None


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.view.resize(1000, 700)
    w.doc = block()
    w.rebuild()
    return w


def test_in_the_app(win):
    w = win
    w.view.sel_faces = {next(k for k, f in enumerate(w.doc.mesh.faces) if f.normal is not None and f.normal[2] > 0.9)}
    w._sketch_on_selected_face()
    i = w.sketch_index
    f = w.doc.features[i]
    assert f.ref_sigs and f.sketch.plane.origin == pytest.approx((20, 15, 10))
    f.sketch.add_rect(-2, -2, 2, 2)
    w.finish_sketch()
    w.doc.features[1].value = 18.0
    w.doc.features[1].version += 1
    w.rebuild()
    assert f.sketch.plane.origin[2] == pytest.approx(18)
    w.leave_face(i)
    w.doc.features[1].value = 12.0
    w.doc.features[1].version += 1
    w.rebuild()
    assert not w.doc.errors and w.doc.features[i].sketch.plane.origin[2] == pytest.approx(18)
    w.follow_face(i)
    assert "doesn't lie" in w.statusBar().currentMessage() and not w.doc.features[i].ref_sigs
    w.doc.features[1].value = 18.0
    w.doc.features[1].version += 1
    w.rebuild()
    w.follow_face(i)
    assert w.doc.features[i].ref_sigs
    w.undo()
    assert not w.doc.features[i].ref_sigs
    assert {FOLLOW_FACE, LEAVE_FACE} <= {a.text() for a in w.step_actions}
