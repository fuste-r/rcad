import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import patterns
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

from test_holes import plate, drill

PLATE = 40 * 30 * 10
HOLE = math.pi * 1.7 ** 2 * 10  # an M3 clearance hole through the plate


def holes_in(doc):
    return round((PLATE - doc.part.volume) / HOLE, 6)


def grid(**kw):
    p = patterns.new_pattern()
    p.update(kw)
    return p


def add_pattern(doc, step, p):
    doc.features.append(Feature("pattern", section_refs=[step], pattern=p))
    doc.rebuild(0)
    return doc.features[-1]


# -- where the copies go

def test_places_in_a_row_a_grid_and_around():
    assert [w[1].tolist() for w in patterns.places(grid(count=3, spacing=5))] == [[5, 0, 0], [10, 0, 0]]
    p = grid(count=2, spacing=5, dir2="-y", count2=2, spacing2=7)
    assert sorted(w[1].tolist() for w in patterns.places(p)) == [[0, -7, 0], [5, -7, 0], [5, 0, 0]]
    around = patterns.new_pattern("circular")
    around.update(count_c=4, angle=360)
    assert [w[3] for w in patterns.places(around)] == [90, 180, 270]  # evenly round
    around.update(count_c=3, angle=90)
    assert [w[3] for w in patterns.places(around)] == [45, 90]  # first to last over 90°


# -- the feature

def test_a_grid_of_holes():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    f = add_pattern(doc, 2, grid(count=4, spacing=10, dir2="y", count2=2, spacing2=20))
    assert doc.errors == {} and holes_in(doc) == 8
    assert f.label() == "Pattern 4 x 2 of #2"


def test_a_bolt_circle_about_a_picked_axis():
    doc = plate()
    drill(doc, at=(30.0, 15.0, 10.0))
    p = patterns.new_pattern("circular", (20.0, 15.0, 0.0), (0.0, 0.0, 1.0))
    p["count_c"] = 6
    f = add_pattern(doc, 2, p)
    assert doc.errors == {} and holes_in(doc) == 6 and f.label() == "Pattern 6 around its axis of #2"


def test_a_boss_is_repeated_too():
    doc = plate()
    s = Sketch(standard_plane("XY"))
    s.add_rect(0, 0, 5, 5)
    doc.features += [Feature("sketch", "B", sketch=s), Feature("extrude", sketch_ref=2, value=-3)]
    add_pattern(doc, 3, grid(count=3, spacing=15))
    assert doc.errors == {} and doc.part.volume == pytest.approx(PLATE + 3 * 5 * 5 * 3)


def test_copies_follow_the_original():
    doc = plate()
    hole = drill(doc, at=(5.0, 5.0, 10.0))
    add_pattern(doc, 2, grid(count=3, spacing=10))
    hole.hole.update(size="M5", d=5.5)
    hole.version += 1
    doc.rebuild()
    assert doc.part.volume == pytest.approx(PLATE - 3 * math.pi * 2.75 ** 2 * 10)


def test_a_copy_off_the_part_or_a_failed_source_is_reported():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    add_pattern(doc, 2, grid(count=3, spacing=30))
    assert doc.errors == {3: "copy 3 lands off the part"}
    doc = plate()
    hole = drill(doc, at=(5.0, 5.0, 10.0))
    hole.hole["from"][0]["dist"] = 500.0  # off its face: the hole fails
    hole.version += 1
    add_pattern(doc, 2, grid())
    assert "which it repeats, failed" in doc.errors[3]


def test_it_stays_after_its_step_and_follows_it_when_steps_move():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    add_pattern(doc, 2, grid(count=2, spacing=10))
    assert "has to stay after" in doc.move_check(3, 1)
    s = Sketch(standard_plane("XY"))
    s.add_rect(0, 0, 1, 1)
    doc.add(Feature("sketch", "X", sketch=s))  # step 4, then moved to the top: everything shifts down one
    doc.move(4, 0)
    assert doc.features[4].kind == "pattern" and doc.features[4].section_refs == [3]
    doc.rebuild(0)
    assert doc.errors == {} and holes_in(doc) == 2


def test_the_worker_builds_patterns_the_same():
    doc = plate()
    drill(doc, at=(5.0, 5.0, 10.0))
    doc.features.append(Feature("pattern", section_refs=[2], pattern=grid(count=4, spacing=10)))
    apply_result(doc, Builder().rebuild(doc.to_dict()))
    assert doc.errors == {} and holes_in(doc) == 4
    again = Document.from_dict(doc.to_dict())
    assert holes_in(again) == 4  # saved and loaded


# -- the tool

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w = MainWindow()
    w.doc = plate()
    drill(w.doc, at=(5.0, 5.0, 10.0))
    w.rebuild()
    return w


def _hole_wall(w):
    return next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is None)


def test_pattern_a_hole_from_its_wall(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.view.sel_faces = {_hole_wall(w)}
    w._update_regions()
    assert "▦ Pattern" in [a.text() for a in w.quick.more_menu.actions()]
    w.pattern()
    bar = w.tool_bar
    assert bar.active and holes_in(w.doc) == 3  # the default: 3 in a row, 10 apart
    assert not bar.fields["count2"].isVisibleTo(bar) and not bar.fields["count_c"].isVisibleTo(bar)
    bar.fields["count"].setText("4")
    bar._set_choice("dir2", "y")
    bar._changed()
    assert bar.fields["count2"].isVisibleTo(bar) and holes_in(w.doc) == 8
    bar.fields["count"].setText("2.5")
    assert not bar.fields["count"].is_valid()  # whole numbers only
    bar.fields["count"].setText("4")
    bar.finish()
    assert w.features.item(3).text() == "3: Pattern 4 x 2 of #2"
    w.edit_feature(w.features.item(3))
    w.tool_bar.fields["spacing"].setText("8")
    w.cancel()
    assert w.doc.features[3].pattern["spacing"] == 10 and holes_in(w.doc) == 8


def test_around_a_picked_round_edge(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.view.sel_faces = {_hole_wall(w)}
    # the axis: a round edge of another hole would do; here, the hole's own rim, turned about itself
    rim = next(i for i, e in enumerate(w.doc.mesh._edge_shapes) if e.geom_type.name == "CIRCLE")
    w.view.sel_edges = {rim}
    w.pattern()
    assert w.tool_bar.choices["type"][1].current == "circular"
    assert w.tool_bar.choices["axis"][1].current == "picked"
    w.tool_bar._set_choice("axis", "z")  # about Z through 0: copies swing round the corner, off the plate
    w.tool_bar._changed()
    assert "lands off the part" in w.tool_bar.error_label.text()
    w.cancel()
    assert len(w.doc.features) == 3


def test_pattern_from_the_layers_panel(qapp, monkeypatch):
    w = _window(monkeypatch)
    w.features.setCurrentRow(2)
    next(a for a in w.step_actions if a.text() == "Pattern this step…").trigger()
    assert w.tool_bar.active and holes_in(w.doc) == 3
    w.tool_bar.finish()
    w.features.setCurrentRow(0)  # a sketch can't be patterned
    w.pattern(0)
    assert not w.tool_bar.active and len(w.doc.features) == 4
