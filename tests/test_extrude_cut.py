"""Cut: an extrude taken away from the model, toward the side the model is on; and the merge scope, which bodies
an extrude joins or cuts."""
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.patterns import new_pattern
from rcad.refs import body_signature
from rcad.sketch import Sketch, SketchPlane, standard_plane


def rect(x0, y0, x1, y1, z=0.0):
    sk = Sketch(SketchPlane((0, 0, z), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(x0, y0, x1, y1)
    return sk


def slabs(*more) -> Document:
    """Two 20 x 20 x 10 blocks, 10 apart (x 0 to 20 and 30 to 50), and a sketch over both on their tops."""
    doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 20)), Feature("extrude", sketch_ref=0, value=10.0),
                    Feature("sketch", "B", sketch=rect(30, 0, 50, 20)),
                    Feature("extrude", sketch_ref=2, value=10.0, new_body=True),
                    Feature("sketch", "Slot", sketch=rect(10, 5, 40, 15, 10.0)), *more])
    doc.rebuild()
    return doc


def volumes(doc):
    return [round(s.volume, 3) for s in doc.part.solids()]


# -- the kernel
def test_flip_goes_the_other_way_and_is_kept_in_the_file():
    f = Feature("extrude", sketch_ref=4, value=4.0, cut=True)
    doc = slabs(f)
    assert volumes(doc) == [4000, 4000]  # (up, out of the blocks: nothing cut)
    f.flip = True
    f.version += 1
    doc.rebuild()
    assert not doc.errors and volumes(doc) == [3600, 3600]
    again = Document.from_dict(doc.to_dict())
    assert again.features[-1].flip and volumes(again) == [3600, 3600]
    assert "flip" not in Feature("extrude").to_dict()


@pytest.mark.parametrize("only", [0, 1])
def test_a_cut_kept_to_one_body(only):
    f = Feature("extrude", sketch_ref=4, value=4.0, cut=True, flip=True)
    doc = slabs()
    f.ref_sigs = [body_signature(doc.part.solids()[only])]
    doc.features.append(f)
    doc.rebuild()
    want = [4000, 4000]
    want[only] = 3600
    assert not doc.errors and volumes(doc) == want
    assert "1 body only" in f.label()
    doc.features[2 * only].sketch.points[2][1] = doc.features[2 * only].sketch.points[3][1] = 22.0  # the body grows: followed
    doc.rebuild(0)
    want[only] = 4400 - 400
    assert not doc.errors and [round(v) for v in volumes(doc)] == want


def test_a_join_kept_to_one_body_leaves_the_other_apart():
    doc = slabs()
    f = Feature("extrude", sketch_ref=4, value=4.0)
    doc.features.append(f)
    doc.rebuild()
    assert volumes(doc) == [9200]  # (all it meets: a bridge)
    f.ref_sigs = [body_signature(slabs().part.solids()[0])]
    f.version += 1
    doc.rebuild()
    assert not doc.errors and sorted(volumes(doc)) == [4000, 5200]


def test_a_body_that_is_gone_is_said():
    f = Feature("extrude", sketch_ref=4, value=4.0, cut=True, flip=True)
    doc = slabs()
    f.ref_sigs = [body_signature(doc.part.solids()[1])]
    doc.features.append(f)
    doc.features[3].visible = False
    doc.rebuild(0)
    assert "body" in doc.errors[5]


def test_copies_of_a_cut_kept_to_one_body_are_kept_to_it_too():
    doc = slabs()
    first = Feature("sketch", "Hole", sketch=rect(16, 2, 18, 4, 10.0))
    cut = Feature("extrude", sketch_ref=5, value=4.0, cut=True, flip=True, ref_sigs=[body_signature(doc.part.solids()[0])])
    p = dict(new_pattern("linear"), count=2, spacing=-12.0)
    doc.features += [first, cut, Feature("pattern", section_refs=[6], pattern=p)]
    doc.rebuild()
    assert not doc.errors and volumes(doc) == [4000 - 32, 4000]
    p["spacing"] = 17.0  # onto the other block: not its to cut
    doc.features[-1].version += 1
    doc.rebuild(0)
    assert "lands off the body" in doc.errors[7] and volumes(doc) == [4000 - 16, 4000]


@pytest.mark.parametrize("z, flips", [(10.0, True), (0.0, False), (15.0, True), (-5.0, False), (3.0, False), (7.0, True)])
def test_a_cut_starts_toward_the_model(z, flips):
    doc = slabs(Feature("sketch", "C", sketch=rect(5, 5, 8, 8, z)))
    assert doc.cut_flips(5, 10.0, None) is flips


# -- the tool
@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])

    def box(*a, **k):
        raise AssertionError(f"a message box: {a[2]}")
    monkeypatch.setattr(QMessageBox, "information", box)
    monkeypatch.setattr(QMessageBox, "warning", box)
    w = MainWindow()
    w.resize(1300, 900)
    w.view.resize(1000, 700)
    w.doc = slabs()
    w._last_extrude = 4.0
    w.rebuild()
    w.view.planes_on = set()
    w.view.camera.look_at_plane((25, 10, 5), (0.3, -0.6, 0.75), (1, 0.5, 0), 120)
    return w


def click(w, p, button=Qt.LeftButton):
    q = w.view.camera.project(np.array([p], float), w.view.width(), w.view.height())[0]
    QTest.mouseClick(w.view, button, Qt.NoModifier, QPoint(int(round(q[0])), int(round(q[1]))))


LEFT, RIGHT = (3, 3, 10), (47, 3, 10)


def test_cut_takes_the_shape_away_whichever_way_the_sketch_faces(win):
    w = win
    QTest.keyClick(w.view, Qt.Key_E, Qt.ShiftModifier)
    assert w.tool_bar.active and volumes(w.doc) == [3600, 3600]
    f = w.doc.features[-1]
    assert f.cut and f.flip and f.value == 4.0
    w.tool_bar.set_values({"distance": 6.0})  # a size typed goes the same way
    assert volumes(w.doc) == [3400, 3400]
    w.tool_bar.buttons["flip"].click()
    assert "Nothing to cut" in w.tool_bar.error_label.text() and not w.tool_bar.tick.isEnabled()
    w.tool_bar.buttons["flip"].click()
    assert w.tool_bar.tick.isEnabled()
    w.tool_bar.finish()
    assert not w.tool_bar.active and volumes(w.doc) == [3400, 3400]
    w.undo()
    assert volumes(w.doc) == [4000, 4000]


def test_only_the_bodies_clicked_are_cut(win):
    w = win
    w.extrude_cut()
    assert w.tool_bar.choices["scope"][1].current == "all" and not w.view.sel_faces
    w.tool_bar.choices["scope"][0].click()  # starts with those it meets
    assert w._selected_bodies() == [0, 1] and volumes(w.doc) == [3600, 3600]
    assert "Click a body" in w.tool_bar.hint_label.text() and not w.tool_bar.hint_label.isHidden()
    click(w, RIGHT)
    assert volumes(w.doc) == [3600, 4000] and w._selected_bodies() == [0]
    click(w, LEFT)
    assert "Click the bodies" in w.tool_bar.error_label.text() and not w.view.sel_faces
    click(w, RIGHT)
    assert volumes(w.doc) == [4000, 3600] and w._selected_bodies() == [1]
    QTest.keyClick(w.view, Qt.Key_Return)  # (the view has the keyboard after a click)
    assert not w.tool_bar.active and volumes(w.doc) == [4000, 3600] and not w.view.sel_faces
    # and again later: as it was left
    w.edit_feature(w.features.item(5))
    assert w.tool_bar.choices["scope"][1].current == "picked" and w._selected_bodies() == [1]
    w.tool_bar.choices["scope"][0].click()
    assert volumes(w.doc) == [3600, 3600]
    w.tool_bar.cancel()
    assert volumes(w.doc) == [4000, 3600]


def test_an_extrude_joins_only_the_bodies_picked(win):
    w = win
    w.extrude()
    assert volumes(w.doc) == [9200]
    w.tool_bar.choices["scope"][0].click()
    click(w, RIGHT)  # on the one body it has all become: the block under the click
    assert sorted(volumes(w.doc)) == [4000, 5200]
    w.tool_bar.set_values({"mode": "new"})  # a body of its own joins none
    assert not w.tool_bar.choices["scope"][0].isVisibleTo(w.tool_bar) and sorted(volumes(w.doc)) == [1200, 4000, 4000]


def test_bodies_selected_first_are_the_ones_cut(win):
    w = win
    w.view.sel_faces = w._body_faces(1)
    w.extrude_cut()
    assert w.tool_bar.choices["scope"][1].current == "picked" and volumes(w.doc) == [4000, 3600]


def test_with_one_body_there_is_nothing_to_choose(win):
    w = win
    w.doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 20)), Feature("extrude", sketch_ref=0, value=10.0)])
    w.rebuild()
    w.features.setCurrentRow(-1)
    w.extrude_cut()  # the only sketch is the block's own outline
    assert not w.tool_bar.active and "Draw the shape to cut" in w.picks.text.text()
    w.doc.features.append(Feature("sketch", "C", sketch=rect(5, 5, 8, 8, 10.0)))
    w.rebuild()
    w.extrude_cut()
    assert "scope" not in w.tool_bar.choices and volumes(w.doc) == [4000 - 9 * 4]


def test_cut_with_no_part_yet(win):
    w = win
    w.doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 20))])
    w.rebuild()
    w.extrude_cut()
    assert "nothing to cut" in w.picks.text.text()
    w.picks.button.click()
    assert w.tool_bar.active and not w.doc.features[-1].cut


def test_cut_from_within_the_sketch(win):
    w = win
    w.enter_sketch(4)
    QTest.keyClick(w.view, Qt.Key_E, Qt.ShiftModifier)
    assert w.mode == "model" and w.tool_bar.active and volumes(w.doc) == [3600, 3600]


def test_a_formula_in_a_cut_is_kept(win):
    w = win
    w.doc.variables = {"deep": 3.0}
    w.extrude_cut()
    w.tool_bar.fields["distance"].setText("deep")
    assert volumes(w.doc) == [3700, 3700]
    w.tool_bar.finish()
    assert w.doc.features[-1].exprs["value"][0] == "deep"


def test_a_cut_has_its_own_icon_in_the_history(win):
    from rcad import icons
    w = win
    w.extrude_cut()
    w.tool_bar.finish()
    assert icons.for_step(w.doc.features[-1]) == "extrude_cut" and icons.for_step(w.doc.features[1]) == "extrude"


def test_an_error_goes_under_the_settings_not_beside_them(win):
    w = win
    w.view.resize(780, 520)
    w.extrude_cut()
    wide, high = w.tool_bar.width(), w.tool_bar.height()
    w.tool_bar.set_error("Something long is wrong with this step and it is said in full here, however long it takes to say it, really")
    assert w.tool_bar.width() <= max(wide, 780) and w.tool_bar.height() > high
