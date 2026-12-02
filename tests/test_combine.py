"""Bodies kept apart (extrude or revolve as a new body) and combined by union, subtract or intersect."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.kernel import Document, Feature
from rcad.worker import Builder, apply_result

from test_split import block, body_sig, volumes


def apart(*blocks):
    """Blocks as (x0, y0, x1, y1, height), each extruded as a new body."""
    feats = []
    for b in blocks:
        s, e = block(*b)
        e.sketch_ref, e.new_body = len(feats), True
        feats += [s, e]
    d = Document(feats)
    d.rebuild(0)
    assert not d.errors, d.errors
    return d


PLATE, POST, FAR = (0, 0, 40, 30, 10), (30, 10, 50, 20, 20), (100, 0, 110, 10, 5)


def of_volume(doc, v):
    return next(i for i, s in enumerate(doc.part.solids()) if abs(s.volume - v) < 1e-6)


def combine(doc, volumes_, **kw):
    doc.features.append(Feature("combine", ref_sigs=[body_sig(doc, of_volume(doc, v)) for v in volumes_], **kw))
    doc.rebuild(0)
    return doc.features[-1]


def test_a_new_body_stays_apart_where_it_overlaps():
    doc = apart(PLATE, POST, FAR)
    assert volumes(doc) == [500, 4000, 12000]
    assert doc.features[3].label() == "Extrude new body (20 mm) of #2"
    assert Feature.from_dict(doc.features[3].to_dict()).new_body
    joined = apart(PLATE)
    s, e = block(*POST)
    e.sketch_ref = 2
    joined.features += [s, e]  # not a new body: joins the plate
    joined.rebuild(0)
    assert volumes(joined) == [15000] and "new_body" not in joined.features[3].to_dict()


@pytest.mark.parametrize("op, copy, expect, label", [
    ("union", False, [500, 15000], "Union x2"),
    ("subtract", False, [500, 11000], "Subtract 1 from a body"),
    ("subtract", True, [500, 4000, 11000], "Subtract 1 from a body (keep tools)"),
    ("intersect", False, [500, 1000], "Intersect x2"),
    ("intersect", True, [500, 1000, 4000, 12000], "Intersect x2 (keep originals)"),
])
def test_union_subtract_and_intersect(op, copy, expect, label):
    doc = apart(PLATE, POST, FAR)
    f = combine(doc, [12000, 4000], op=op, copy=copy)
    assert not doc.errors, doc.errors
    assert volumes(doc) == expect and f.label() == label
    g = Feature.from_dict(f.to_dict())
    assert (g.op, g.copy) == (op, copy)


def test_subtract_the_other_way_and_follow_changes():
    doc = apart(PLATE, POST, FAR)
    f = combine(doc, [4000, 12000], op="subtract")  # the plate from the post
    assert volumes(doc) == [500, 3000]
    post = doc.features[2].sketch
    for p in post.points:
        if p[0] == 50:
            p[0] = 60.0  # the post grows: the step follows it
    post.version += 1
    doc.rebuild(0)
    assert not doc.errors and volumes(doc) == [500, 5000]
    r = Builder().rebuild(doc.to_dict())  # in the worker too
    apply_result(doc, r)
    assert not r["errors"] and len(f.ref_sigs) == 2


def test_what_cannot_be_combined():
    doc = apart(PLATE, POST, FAR)
    combine(doc, [12000, 500], op="union")
    assert "don't touch" in doc.errors[6]
    doc.features[-1].op, doc.features[-1].version = "intersect", 1
    doc.rebuild(0)
    assert "don't all overlap" in doc.errors[6]
    doc.features[-1].op, doc.features[-1].version = "subtract", 2
    doc.rebuild(0)
    assert "don't overlap" in doc.errors[6]
    doc.features[-1].op, doc.features[-1].version = "xor", 3
    doc.rebuild(0)
    assert "union, subtract or intersect" in doc.errors[6]


def test_revolve_as_a_new_body():
    from rcad.sketch import Sketch, standard_plane
    doc = apart(PLATE)
    sk = Sketch(standard_plane("XZ"))
    sk.add_rect(0, 0, 5, 20)  # a 5-radius rod up the Z axis, half inside the plate's corner
    doc.features += [Feature("sketch", "R", sketch=sk), Feature("revolve", sketch_ref=2, value=360, new_body=True)]
    doc.rebuild(0)
    assert not doc.errors, doc.errors
    assert len(doc.part.solids()) == 2 and doc.features[3].label().startswith("Revolve new body")


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.resize(1000, 700)
    w.doc = apart(PLATE, POST, FAR)
    w.rebuild()
    w.refresh()
    return w


def select(w, *vols):
    w.view.sel_faces = set().union(*(w._body_faces(of_volume(w.doc, v)) for v in vols))
    w._update_regions()


def test_combine_in_the_app(win):
    w = win
    select(w, 4000, 12000)
    assert w.quick.labels()[:5] == ["✥ Move", "⇋ Mirror", "∪ Union", "− Subtract", "∩ Intersect"]
    w.combine_bodies("subtract")
    bar = w.tool_bar
    f = w.doc.features[-1]
    assert bar.active and f.kind == "combine" and volumes(w.doc) == [500, 11000]  # from the largest
    assert bar.fields.get("first") is None and bar.choices["first"][0].isVisibleTo(bar)
    bar._cycle("first")  # from the post instead
    assert volumes(w.doc) == [500, 3000]
    bar._cycle("copy")
    assert volumes(w.doc) == [500, 3000, 12000]
    bar._cycle("op")  # intersect (keeping both)
    assert volumes(w.doc) == [500, 1000, 4000, 12000] and not bar.choices["first"][0].isVisibleTo(bar)
    bar._cycle("op")  # union: nothing to keep
    assert volumes(w.doc) == [500, 15000] and not bar.choices["copy"][0].isVisibleTo(bar)
    bar.finish()
    assert w.doc.features[-1].label() == "Union x2"
    w.undo()
    assert volumes(w.doc) == [500, 4000, 12000]


def test_edit_and_cancel_puts_it_back(win):
    w = win
    select(w, 4000, 12000)
    w.combine_bodies("subtract")
    w.tool_bar._cycle("first")
    w.tool_bar.finish()
    assert volumes(w.doc) == [500, 3000]
    w.edit_feature(w.features.item(w._row_of(len(w.doc.features) - 1)))
    assert w.tool_bar.choices["op"][1].current == "subtract"
    w.tool_bar._cycle("op")
    assert volumes(w.doc) == [500, 1000]
    w.tool_bar.cancel()
    assert volumes(w.doc) == [500, 3000]


def test_one_body_is_not_enough(win):
    w = win
    select(w, 12000)
    n = len(w.doc.features)
    w.combine_bodies()
    assert len(w.doc.features) == n and not w.tool_bar.active
    assert "∪ Union" not in w.quick.labels()


def test_new_body_in_the_extrude_bar(win):
    w = win
    s, e = block(0, 0, 10, 10, 5)
    w.doc.features.append(s)
    w.rebuild()
    w._extrude_session(Feature("extrude", sketch_ref=len(w.doc.features) - 1, value=15), "Extrude",
                       new=True)
    bar = w.tool_bar
    assert volumes(w.doc) == [500, 4000, 12500]  # add: joins the plate
    while bar.choices["mode"][1].current != "new":
        bar._cycle("mode")
    assert volumes(w.doc) == [500, 1500, 4000, 12000] and w.doc.features[-1].new_body
    bar.finish()
