"""Modelled ISO threads: outside on a rod, inside a hole; the size fitted to the face, and the step
following its face."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from build123d import GeomType, Location, Solid
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import refs, threads
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result


def rod(r=2.5, height=12.0, plate=False):
    """A rod of radius r standing on the XY plane, or (plate) a 20 x 20 plate with a hole of radius r."""
    sk = Sketch(standard_plane("XY"))
    if plate:
        sk.add_rect(-10, -10, 10, 10)
    sk.add_circle(sk.add_point(0, 0), r)
    doc = Document([Feature("sketch", "S", sketch=sk),
                    Feature("extrude", sketch_ref=0, value=height, profiles=[(9.0, 9.0)] if plate else None)])
    doc.rebuild(0)
    assert not doc.errors, doc.errors
    return doc


def round_face(part):
    return next(f for f in part.faces() if f.geom_type == GeomType.CYLINDER)


def thread(doc, size=None, length=0.0, **kw):
    face = round_face(doc.part)
    t = {**threads.new_thread(size or threads.default_size(face)), **kw}
    doc.features.append(Feature("thread", thread=t, value=length,
                                ref_sigs=[refs.face_signature(refs.Topology(doc.part), face)]))
    doc.rebuild(0)
    return doc.features[-1]


def test_sizes_fitted_to_the_face():
    assert threads.default_size(round_face(rod(2.5).part)) == "M5"
    assert threads.default_size(round_face(rod(4.0).part)) == "M8"
    assert threads.default_size(round_face(rod(threads.minor("M6") / 2, plate=True).part)) == "M6"  # a tap drill
    assert threads.default_size(round_face(rod(2.1, plate=True).part)) == "M5"


def test_a_bolt_thread_with_its_lead_in():
    doc = rod()
    before = doc.part.volume
    f = thread(doc)
    assert not doc.errors, doc.errors
    assert f.label() == "Thread M5x0.8" and f.thread["external"] and f.thread["span"] == pytest.approx(12)
    cut = before - doc.part.volume
    assert 25 < cut < 60 and len(doc.part.solids()) == 1 and doc.part.is_valid
    bb = doc.part.bounding_box()
    assert bb.max.Z == pytest.approx(12) and bb.max.X < 2.5 + 1e-6
    f.thread = {**f.thread, "lead_in": False}
    f.version += 1
    doc.rebuild(0)
    assert before - doc.part.volume < cut  # no bevel at the free top


def test_left_hand_and_part_of_the_length():
    doc = rod()
    f = thread(doc, length=5.0, left=True)
    assert not doc.errors and f.label() == "Thread M5x0.8, left-hand, 5 mm"
    whole = rod()
    thread(whole)
    assert doc.part.volume > whole.part.volume  # less of it is threaded
    top = [f for f in doc.part.faces() if f.geom_type == GeomType.CYLINDER and abs(f.radius - 2.5) < 1e-6]
    assert top and min(f.bounding_box().min.Z for f in top) < 1  # the bottom stays plain
    assert Feature.from_dict(f.to_dict()).thread == f.thread


def test_a_tapped_hole():
    doc = rod(threads.minor("M6") / 2, plate=True)
    before = doc.part.volume
    f = thread(doc)
    assert not doc.errors, doc.errors
    assert f.thread["size"] == "M6" and not f.thread["external"] and doc.part.volume < before
    assert doc.part.bounding_box().max.X == pytest.approx(10)


def test_too_big_or_small_and_following_the_face():
    doc = rod()
    f = thread(doc, size="M12")
    assert "too thin for M12" in doc.errors[2]
    f.thread, f.version = {**f.thread, "size": "M5"}, 1
    doc.rebuild(0)
    assert not doc.errors
    doc.features[1].value, doc.features[1].version = 20.0, 1  # the rod grows: all of it is threaded still
    doc.rebuild(0)
    assert not doc.errors and f.thread["span"] == pytest.approx(20)
    r = Builder().rebuild(doc.to_dict())  # in the worker too
    assert not r["errors"]
    apply_result(doc, r)
    assert f.thread["span"] == pytest.approx(20)


def test_a_bolt_with_a_head_is_not_cut_into():
    head = Solid.make_cylinder(4, 3) + Solid.make_cylinder(2.5, 15).moved(Location((0, 0, 0)))
    head = head.clean()
    face = next(f for f in head.faces() if f.geom_type == GeomType.CYLINDER and abs(f.radius - 2.5) < 1e-6)
    out = threads.cut(head, face, threads.new_thread("M5"))
    big = next(f for f in out.faces() if f.geom_type == GeomType.CYLINDER and abs(f.radius - 4) < 1e-6)
    assert big.area == pytest.approx(2 * 3.141592653589793 * 4 * 3)  # the head's side is whole


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_thread_tool(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = rod()
    w.rebuild()
    w.refresh()
    m = w.doc.mesh
    side = next(i for i, s in enumerate(m._face_shapes) if s.geom_type == GeomType.CYLINDER)
    w.view.sel_faces = {side}
    w._update_regions()
    assert "🔩 Thread" in {a.text() for a in w.quick.more_menu.actions()}
    w.thread()
    bar = w.tool_bar
    f = w.doc.features[-1]
    assert bar.active and f.kind == "thread" and not w.doc.errors
    assert bar.choices["size"][1].current == "M5" and bar.fields["length"].value() == pytest.approx(12)
    bar.fields["length"].setText("4")
    assert f.value == pytest.approx(4)
    bar._cycle("hand")
    assert f.thread["left"] and not w.doc.errors
    bar.fields["length"].setText("12")
    assert f.value == 0  # all of it again
    bar.finish()
    assert w.doc.features[-1].label() == "Thread M5x0.8, left-hand"
    w.edit_feature(w.features.item(w._row_of(len(w.doc.features) - 1)))
    assert w.tool_bar.choices["hand"][1].current == "left"
    w.tool_bar._cycle("lead_in")
    w.tool_bar.cancel()
    assert w.doc.features[-1].thread["lead_in"]
    w.undo()
    assert len(w.doc.features) == 2
    w.view.sel_faces = {next(i for i, s in enumerate(m._face_shapes) if s.geom_type != GeomType.CYLINDER)}
    w.thread()  # a flat face: refused
    assert len(w.doc.features) == 2 and not w.tool_bar.active


def test_inch_sizes():
    assert threads.pitch("1/4-20") == pytest.approx(1.27) and threads.nominal("1/4-20") == pytest.approx(6.35)
    assert threads.size_words("1/4-20") == "1/4-20 UNC" and threads.size_words("M6") == "M6x1"
    assert threads.describe(threads.new_thread("3/8-16"), 0) == "Thread 3/8-16 UNC"
    assert threads.default_size(round_face(rod(3.175).part)) == "1/4-20"  # a 1/4" rod
    assert threads.default_size(round_face(rod(3.0).part)) == "M6"
    assert threads.default_size(round_face(rod(2.5, plate=True).part)) == "M6"  # (a Ø5 hole: metric, not 1/4-20)
