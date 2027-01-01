"""Revolve, Sweep, Loft and Hole kept to the bodies picked, as an extrude is; and a cut "through all"."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from rcad import holes
from rcad.kernel import Document, Feature
from rcad.patterns import new_pattern
from rcad.refs import body_signature
from rcad.sketch import Sketch, SketchPlane
from test_extrude_cut import LEFT, RIGHT, click, rect, slabs, volumes, win  # noqa: F401


def upright(x, y0, y1, z0, z1):
    """A rectangle in the plane at x, facing along X."""
    sk = Sketch(SketchPlane((x, 0, 0), (0, 1, 0), (1, 0, 0)))
    sk.add_rect(y0, z0, y1, z1)
    return sk


def bar(kind):
    """The steps of a 4 x 4 bar along both blocks of `slabs`, from x -5 to 55, inside them: sketches, then the shape."""
    first = Feature("sketch", "End", sketch=upright(-5, 8, 12, 4, 8))
    if kind == "loft":
        return [first, Feature("sketch", "Far", sketch=upright(55, 8, 12, 4, 8)), Feature("loft", section_refs=[5, 6], cut=True)]
    path = Sketch(SketchPlane((0, 10, 6), (1, 0, 0), (0, 0, 1)))
    path.add_line(path.add_point(-5, 0), path.add_point(55, 0))
    return [first, Feature("sketch", "Path", sketch=path), Feature("sweep", sketch_ref=5, path_ref=6, cut=True)]


def ring():
    """A groove turned about x = 25: 4 wide and 2 deep, through the inner corners of both blocks."""
    sk = Sketch(SketchPlane((25, 10, 0), (1, 0, 0), (0, -1, 0)))
    sk.add_rect(8, 8, 12, 10)
    return [Feature("sketch", "Groove", sketch=sk), Feature("revolve", sketch_ref=5, value=360.0, axis="v", cut=True)]


def into(x, **settings):
    h = {**holes.new_hole("M4", "plain"), "through": True, **settings}
    return Feature("hole", face=((x, 10.0, 10.0), (0.0, 0.0, 1.0)), hole=h)


@pytest.mark.parametrize("steps", [lambda: bar("sweep"), lambda: bar("loft"), ring], ids=["sweep", "loft", "revolve"])
def test_a_cut_of_any_kind_kept_to_one_body(steps):
    doc = slabs(*steps())
    assert not doc.errors
    both = volumes(doc)
    assert all(v < 3990 for v in both)
    f = doc.features[-1]
    f.ref_sigs = [body_signature(slabs().part.solids()[1])]
    f.version += 1
    doc.rebuild()
    assert not doc.errors and volumes(doc) == [4000, both[1]] and "1 body only" in f.label()
    again = Document.from_dict(doc.to_dict())
    assert volumes(again) == [4000, both[1]]


def stacked(*more):
    """A 20 x 20 x 10 block and another of the same size right above it, 5 apart."""
    doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 20)), Feature("extrude", sketch_ref=0, value=10.0),
                    Feature("sketch", "B", sketch=rect(0, 0, 20, 20, 15.0)),
                    Feature("extrude", sketch_ref=2, value=10.0, new_body=True), *more])
    doc.rebuild()
    return doc


def test_a_hole_kept_to_the_body_it_starts_in():
    f = into(10.0)
    f.face = ((10.0, 10.0, 25.0), (0.0, 0.0, 1.0))
    doc = stacked(f)
    assert not doc.errors
    low, high = volumes(doc)
    assert low == high < 4000
    f.ref_sigs = f.ref_sigs + [body_signature(stacked().part.solids()[1])]
    for _ in range(2):  # (its face and the body are both followed, again and again)
        f.version += 1
        doc.rebuild()
        assert not doc.errors and volumes(doc) == [4000, high]
        assert sorted(g["kind"] for g in f.ref_sigs) == ["body", "face"]
    f.ref_sigs = [g for g in f.ref_sigs if g["kind"] == "face"] + [body_signature(stacked().part.solids()[0])]
    f.hole.update(through=False, depth=5.0)
    f.version += 1
    doc.rebuild()
    assert "doesn't cut" in doc.errors[4]


def test_copies_of_a_hole_kept_to_a_body_are_kept_to_it():
    f = into(6.0)
    f.face = ((6.0, 10.0, 25.0), (0.0, 0.0, 1.0))
    f.ref_sigs = [body_signature(stacked().part.solids()[1])]
    doc = stacked(f)
    one = 4000 - volumes(doc)[1]
    doc.features.append(Feature("pattern", section_refs=[4], pattern=dict(new_pattern("linear"), count=2, spacing=8.0)))
    doc.rebuild()
    assert not doc.errors and volumes(doc)[0] == 4000 and volumes(doc)[1] == pytest.approx(4000 - 2 * one, abs=0.01)


@pytest.mark.parametrize("value, flip", [(1.0, True), (-1.0, False)])
def test_through_all_follows_the_thickness(value, flip):
    f = Feature("extrude", sketch_ref=4, value=value, cut=True, flip=flip, through=True)
    doc = slabs(f)
    assert not doc.errors and volumes(doc) == [3000, 3000] and "through all" in f.label()
    doc.features[4].sketch.plane = SketchPlane((0, 0, 30.0), (1, 0, 0), (0, 0, 1))
    doc.features[1].value = 25.0
    doc.rebuild(0)
    assert not doc.errors and sorted(volumes(doc)) == [3000, 7500]
    again = Document.from_dict(doc.to_dict())
    assert again.features[-1].through and sorted(volumes(again)) == [3000, 7500]
    assert "through" not in Feature("extrude").to_dict()


def test_through_all_away_from_the_model_is_said():
    doc = slabs(Feature("extrude", sketch_ref=4, value=1.0, cut=True, through=True))
    assert "Flip" in doc.errors[5]


def test_through_all_means_nothing_unless_it_cuts():
    doc = slabs(Feature("extrude", sketch_ref=4, value=4.0, through=True))
    assert volumes(doc) == [9200] and "through" not in doc.features[-1].label()


# -- the tools
def test_through_all_in_the_settings(win):  # noqa: F811
    w, bar = win, win.tool_bar
    w.extrude_cut()
    end = bar.choices["end"][0]
    assert end.isVisibleTo(bar) and bar.fields["distance"].isVisibleTo(bar)
    bar.set_values({"end": "through"})
    assert volumes(w.doc) == [3000, 3000] and not bar.fields["distance"].isVisibleTo(bar)
    bar.buttons["flip"].click()
    assert "Flip" in bar.error_label.text() and not bar.tick.isEnabled()
    bar.buttons["flip"].click()
    bar.set_values({"mode": "add"})  # only a cut has it
    assert not end.isVisibleTo(bar) and bar.fields["distance"].isVisibleTo(bar) and not w.doc.features[-1].through
    bar.set_values({"mode": "cut"})
    assert w.doc.features[-1].through
    bar.finish()
    w.edit_feature(w.features.item(5))
    assert bar.choices["end"][1].current == "through" and not bar.fields["distance"].isVisibleTo(bar)
    bar.set_values({"end": "depth"})
    assert volumes(w.doc) == [3600, 3600]
    bar.cancel()
    assert volumes(w.doc) == [3000, 3000]


@pytest.mark.parametrize("steps", [lambda: bar("sweep"), lambda: bar("loft"), ring], ids=["sweep", "loft", "revolve"])
def test_only_the_bodies_clicked(win, steps):  # noqa: F811
    w = win
    made = steps()
    w.doc = slabs(*made)
    w.rebuild()
    both = volumes(w.doc)
    row = len(w.doc.features) - 1
    w.edit_feature(w.features.item(row))
    w.tool_bar.choices["scope"][0].click()
    assert w._selected_bodies() == [0, 1] and volumes(w.doc) == both
    click(w, LEFT)
    assert volumes(w.doc) == [4000, both[1]] and w._selected_bodies() == [1]
    QTest.keyClick(w.view, Qt.Key_Return)
    assert not w.tool_bar.active and volumes(w.doc) == [4000, both[1]] and not w.view.sel_faces
    w.undo()
    assert volumes(w.doc) == both


def test_a_hole_only_in_the_bodies_clicked(win):  # noqa: F811
    w = win
    top = next(i for i, g in enumerate(w.doc.mesh.faces) if g.normal is not None and g.normal[2] > 0.9 and g.center[0] < 20)
    w.view.sel_faces = {top}
    w.hole()
    f = w.doc.features[-1]
    assert w.tool_bar.active and volumes(w.doc)[0] < 4000
    w.tool_bar.choices["scope"][0].click()
    assert w._selected_bodies() == [0] and w.tool_bar.tick.isEnabled()
    click(w, RIGHT)
    assert w._selected_bodies() == [0, 1]
    click(w, RIGHT)
    assert "Click the bodies" not in w.tool_bar.error_label.text()
    w.tool_bar.set_values({"size": "M6"})
    assert w._selected_bodies() == [0] and volumes(w.doc)[1] == 4000
    w.tool_bar.finish()
    assert len(f.body_sigs()) == 1 and len(f.ref_sigs) == 2


def test_a_cut_that_takes_nothing_is_said(win):  # noqa: F811
    w = win
    far = Sketch(SketchPlane((25, 10, 0), (1, 0, 0), (0, -1, 0)))
    far.add_rect(60, 8, 62, 10)
    w.doc = slabs(Feature("sketch", "Far", sketch=far))
    w.rebuild()
    w._revolve_session(Feature("revolve", sketch_ref=5, value=360.0, axis="v", cut=True), "Revolve", new=True)
    assert "Nothing to cut" in w.tool_bar.error_label.text() and not w.tool_bar.tick.isEnabled()
    w.tool_bar.cancel()
    assert len(w.doc.features) == 6
