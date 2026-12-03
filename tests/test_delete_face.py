"""Delete face: picked faces are removed and the faces around them extend to close the gap."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane

from test_offset_face import holed
from test_shell import _faces, _window, add, box, top


def rounded():
    """A 40 x 30 x 20 box with its four upright edges rounded (radius 4)."""
    doc = box()
    doc.features.append(Feature("fillet", value=4.0, edges=[tuple(e.center()) for e in doc.part.edges()
                                                           if abs(e.center().Z - 10) < 1e-6]))
    doc.rebuild(0)
    assert not doc.errors
    return doc


def curved(f):
    return f.geom_type.name == "CYLINDER"


def test_remove_fillets_and_a_hole():
    doc = rounded()
    f = add(doc, "delete_face", 0.0, curved)
    assert not doc.errors, doc.errors
    assert doc.part.volume == pytest.approx(40 * 30 * 20) and len(doc.part.faces()) == 6
    assert f.label() == "Delete face x4" and Feature.from_dict(f.to_dict()).kind == "delete_face"
    doc = holed()
    add(doc, "delete_face", 0.0, curved)
    assert not doc.errors and doc.part.volume == pytest.approx(12000)


def test_one_corner_only():
    doc = rounded()
    first = [True]

    def one(f):
        if curved(f) and first[0]:
            first[0] = False
            return True
        return False
    add(doc, "delete_face", 0.0, one)
    assert not doc.errors and len(doc.part.faces()) == 9  # three rounded corners left, one sharp


def test_a_face_that_cannot_go_and_following_changes():
    doc = box()
    add(doc, "delete_face", 0.0, top)  # nothing can close a box's top
    assert "can't remove that face" in doc.errors[2]
    doc = holed()
    add(doc, "delete_face", 0.0, curved)
    sk = doc.features[0].sketch
    for p in sk.points:
        if p[0] == 40:
            p[0] = 50.0  # the plate widens: the hole is still found and removed
    sk.version += 1
    doc.rebuild(0)
    assert not doc.errors and doc.part.volume == pytest.approx(50 * 30 * 10)


def test_other_bodies_are_left_alone():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 10, 10)
    sk.add_rect(30, 0, 40, 10)
    sk.add_circle(sk.add_point(5, 5), 2)
    doc = Document([Feature("sketch", "S", sketch=sk),
                    Feature("extrude", sketch_ref=0, value=10, profiles=[(1.0, 1.0), (35.0, 5.0)])])
    doc.rebuild(0)
    assert sorted(round(s.volume, 3) for s in doc.part.solids()) == [874.336, 1000]
    add(doc, "delete_face", 0.0, curved)
    assert not doc.errors and sorted(round(s.volume, 3) for s in doc.part.solids()) == [1000, 1000]


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_delete_face_in_the_app(qapp, monkeypatch):
    w = _window(monkeypatch, rounded())
    w.view.sel_faces = _faces(w, curved)
    w._update_regions()
    assert "⌫ Delete face" in {a.text() for a in w.quick.more_menu.actions()}
    w.delete_faces()
    assert w.tool_bar.active and w.doc.part.volume == pytest.approx(24000)  # previewed
    w.tool_bar.finish()
    assert w.doc.features[-1].kind == "delete_face" and not w.view.sel_faces
    w.undo()
    assert len(w.doc.features) == 3
    w.view.sel_faces = set()
    w.delete_faces()  # nothing selected: a hint, nothing added
    assert len(w.doc.features) == 3 and not w.tool_bar.active


def test_a_failure_keeps_the_bar_open(qapp, monkeypatch):
    w = _window(monkeypatch, box())
    w.view.sel_faces = _faces(w, top)
    w.delete_faces()
    assert w.tool_bar.active and "can't remove" in (w.doc.errors.get(2) or "")
    w.tool_bar.finish()  # refused: it doesn't work
    assert w.tool_bar.active
    w.tool_bar.cancel()
    assert len(w.doc.features) == 2 and not w.doc.errors
