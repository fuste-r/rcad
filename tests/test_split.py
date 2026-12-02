"""Split bodies by a plane (a world plane, a plane step or a picked face); mirror across a face."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import refs
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def block(x0, y0, x1, y1, height):
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(x0, y0, x1, y1)
    return [Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=-1, value=height)]


def doc_of(*blocks):
    """Blocks as (x0, y0, x1, y1, height), each its own sketch and extrude."""
    feats = []
    for b in blocks:
        s, e = block(*b)
        e.sketch_ref = len(feats)
        feats += [s, e]
    d = Document(feats)
    d.rebuild(0)
    assert not d.errors, d.errors
    return d


def body_sig(doc, i=0):
    return refs.body_signature(doc.part.solids()[i])


def face_sig(doc, where):
    """The flat face whose centre is at `where`."""
    topo = refs.Topology(doc.part)
    face = next(f for f in doc.part.faces() if (f.center() - __import__("build123d").Vector(*where)).length < 1e-6)
    return refs.face_signature(topo, face)


def split(doc, sigs, **kw):
    doc.features.append(Feature("split", ref_sigs=sigs, **kw))
    doc.rebuild(0)
    return doc.features[-1]


def volumes(doc):
    return sorted(round(s.volume, 6) for s in doc.part.solids())


def test_split_by_a_world_plane_keeps_both_halves_apart():
    doc = doc_of((0, 0, 40, 30, 10))
    f = split(doc, [body_sig(doc)], plane="XY", value=4.0)
    assert not doc.errors and volumes(doc) == [4800, 7200]
    assert f.label() == "Split by XY at 4 mm x1"
    f.keep, f.version = "above", f.version + 1
    doc.rebuild(0)
    assert volumes(doc) == [7200] and doc.part.bounding_box().min.Z == pytest.approx(4)
    assert f.label() == "Split by XY at 4 mm, keep above x1"
    f.keep, f.version = "below", f.version + 1
    doc.rebuild(0)
    assert volumes(doc) == [4800]
    assert Feature.from_dict(f.to_dict()).keep == "below"


def test_a_plane_that_misses_and_the_halves_after_later_steps():
    doc = doc_of((0, 0, 40, 30, 10))
    split(doc, [body_sig(doc)], plane="XY", value=12.0)
    assert "doesn't cut" in doc.errors[2]
    doc.features[-1].value, doc.features[-1].version = 5.0, 1
    doc.rebuild(0)
    s, e = block(60, 0, 70, 10, 5)  # a block elsewhere: the halves don't join it, or each other
    e.sketch_ref = 3
    doc.features += [s, e]
    doc.rebuild(0)
    assert not doc.errors and volumes(doc) == [500, 6000, 6000]
    s, e = block(30, 10, 50, 20, 10)  # one that touches both halves joins them (and the block)
    e.sketch_ref = 5
    doc.features += [s, e]
    doc.rebuild(0)
    assert len(doc.part.solids()) == 2


def test_split_by_a_face_follows_the_face():
    doc = doc_of((0, 0, 40, 30, 10), (10, 40, 20, 50, 20))  # a post beside the plate
    sigs = [body_sig(doc, 0) if doc.part.solids()[0].volume > 3000 else body_sig(doc, 1),
            face_sig(doc, (20, 45, 10))]  # the post's side at x = 20
    f = split(doc, sigs, plane="face")
    assert not doc.errors, doc.errors
    assert volumes(doc) == [2000, 6000, 6000] and f.label() == "Split by a face x1"
    post = doc.features[2].sketch
    for p in post.points:
        if p[0] == 20:
            p[0] = 30.0  # the post widens: the split moves with its face
    post.version += 1
    doc.rebuild(0)
    assert not doc.errors and volumes(doc) == [3000, 4000, 9000]  # cut at x = 30 now
    assert len([g for g in f.ref_sigs if g["kind"] == "face"]) == 1


def test_split_by_a_plane_step():
    from rcad import construction
    doc = doc_of((0, 0, 40, 30, 10))
    d = construction.new_plane("offset", "YZ")  # 10 from YZ
    doc.features.append(Feature("plane", datum=d))
    split(doc, [body_sig(doc)], plane="ref", datum_ref=2)
    assert not doc.errors and volumes(doc) == [3000, 9000]


def test_mirror_across_a_face():
    doc = doc_of((0, 0, 40, 30, 10), (50, 0, 60, 10, 5))
    small = next(i for i, s in enumerate(doc.part.solids()) if s.volume < 1000)
    doc.features.append(Feature("mirror", ref_sigs=[body_sig(doc, small), face_sig(doc, (20, 30, 5))],
                                plane="face", copy=True))  # across the plate's back face, y = 30
    doc.rebuild(0)
    assert not doc.errors, doc.errors
    ys = sorted(round(s.bounding_box().min.Y, 6) for s in doc.part.solids())
    assert ys == [0, 0, 50] and doc.features[-1].label() == "Mirror a face (copy) x1"


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_split_in_the_app(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = doc_of((0, 0, 40, 30, 10))
    w.rebuild()
    w.refresh()
    w.view.sel_faces = set(range(len(w.doc.mesh.faces)))  # the whole body
    w.split_bodies()
    bar = w.tool_bar
    assert bar.active and w.doc.features[-1].kind == "split"
    assert bar.choices["plane"][1].current == "XY" and bar.fields["offset"].value() == pytest.approx(5)
    assert len(w.doc.part.solids()) == 2
    bar._cycle("plane")  # XY -> the next world plane, YZ: through the middle again, at x = 20
    assert bar.choices["plane"][1].current == "YZ" and bar.fields["offset"].value() == pytest.approx(20)
    bar.finish()
    assert len(w.doc.part.solids()) == 2 and not w.doc.errors
    w.undo()
    assert len(w.doc.part.solids()) == 1


def test_a_body_and_a_face_offer_the_face(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = doc_of((0, 0, 40, 30, 10), (10, 40, 20, 50, 20))
    w.rebuild()
    w.refresh()
    m = w.doc.mesh
    plate = next(b for b in set(m.face_body) if sum(1 for x in m.face_body if x == b) and
                 w.doc.part.solids()[b].volume > 3000)
    side = next(i for i, fi in enumerate(m.faces) if fi.normal is not None and fi.normal[0] > 0.9
                and m.face_body[i] != plate)
    w.view.sel_faces = w._body_faces(plate) | {side}
    assert w._bodies_and_face() == ([plate], side)
    w.split_bodies()
    bar = w.tool_bar
    assert bar.choices["plane"][1].current == "face" and not bar.fields["offset"].isVisibleTo(bar)
    bar.finish()
    assert volumes(w.doc) == [2000, 6000, 6000]
    w.view.sel_faces = {side}  # a face alone is no body: refused with a hint
    w.split_bodies()
    assert w.doc.features[-1].kind == "split" and not w.tool_bar.active
