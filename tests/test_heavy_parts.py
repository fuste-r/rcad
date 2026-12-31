"""Parts of very many faces: what is known of them is kept between rebuilds (and is the same as worked out
afresh), an imported mesh of tiny faces is offered simplified, and slivers a step leaves are pointed out."""
import numpy as np
import pytest
from build123d import Box, Pos, Sphere, export_stl
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import imports, kernel, refs, shape_cache
from rcad.app import MainWindow
from rcad.files import simplify_within
from rcad.kernel import Document, Feature, mesh_arrays
from rcad.sketch import Sketch, SketchPlane
from rcad.worker import Builder, apply_result


def rect(x0, y0, x1, y1, z=0.0):
    sk = Sketch(SketchPlane((0, 0, z), (1, 0, 0), (0, 0, 1)))
    sk.add_rect(x0, y0, x1, y1)
    return sk


def forget():
    for kept in (shape_cache._faces, shape_cache._edges, shape_cache._bounds):
        kept.now, kept.before, kept.count = {}, {}, 0
    kernel._MESHED.clear()
    refs._RECENT.clear()


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), k
        elif k in ("faces", "edges"):
            assert len(a[k]) == len(b[k]) and all(np.array_equal(p, q) if p is not None else q is None
                                                  for x, y in zip(a[k], b[k]) for p, q in zip(x, y)), k
        else:
            assert a[k] == b[k], k


def drilled(depth=4.0):
    holes = Sketch(SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1)))
    for x in range(5, 40, 10):
        holes.add_circle(holes.add_point(x, 10), 3)
    return Document([Feature("sketch", "A", sketch=rect(0, 0, 40, 20)), Feature("extrude", sketch_ref=0, value=10.0),
                     Feature("sketch", "H", sketch=holes), Feature("extrude", sketch_ref=2, value=-depth, cut=True)])


def test_what_is_kept_is_what_would_be_worked_out_again():
    forget()
    doc = drilled()
    doc.rebuild()
    for depth in (-6.0, -2.0, -6.0):  # (changed, and back)
        doc.features[3].value = depth
        doc.features[3].version += 1
        doc.rebuild()
        kept = mesh_arrays(doc.part)
        forget()
        same(kept, mesh_arrays(doc.part))


def test_faces_that_did_not_change_are_not_drawn_again(monkeypatch):
    forget()
    doc, b = drilled(), Builder()
    b.rebuild(doc.to_dict())
    drawn = []
    real = kernel._face_drawn
    monkeypatch.setattr(kernel, "_face_drawn", lambda f, tol: drawn.append(f) or real(f, tol))
    doc.features.append(Feature("chamfer", value=1.0, edges=[(20, 0, 0)]))
    r = b.rebuild(doc.to_dict())
    assert not r["errors"] and 0 < len(drawn) < len(r["mesh"]["faces"])
    drawn.clear()
    doc.features.append(Feature("chamfer", value=500.0, edges=[(20, 20, 0)]))
    r = b.rebuild(doc.to_dict())
    assert 5 in r["errors"] and not drawn  # (it failed: the same part)


def test_a_moved_or_turned_over_shape_is_not_taken_for_the_same():
    kept = shape_cache.Kept()
    a = Box(1, 1, 1).faces()[0]
    assert kept.get(a, lambda: "a") == "a" == kept.get(a, lambda: "again")
    assert kept.get(Pos(0, 0, 5) * a, lambda: "moved") == "moved"
    assert kept.get(a, lambda: "finer", 0.01) == "finer"
    kept.turn()
    assert kept.get(a, lambda: "again") == "a"  # (one turn later it is still known)
    kept.turn()
    kept.turn()
    assert kept.get(a, lambda: "again") == "again"


def test_the_window_keeps_a_part_that_came_back_the_same():
    doc, b = drilled(), Builder()
    apply_result(doc, b.rebuild(doc.to_dict()))
    part, mesh = doc.part, doc.mesh
    doc.features.append(Feature("chamfer", value=500.0, edges=[(20, 0, 0)]))
    apply_result(doc, b.rebuild(doc.to_dict()))
    assert 4 in doc.errors and doc.part is part and doc.mesh is mesh
    doc.features[4].value = 1.0
    apply_result(doc, b.rebuild(doc.to_dict()))
    assert not doc.errors and doc.part is not part and len(doc.mesh.faces) == len(doc.part.faces())


# -- slivers
def slab(end: float):
    """A 20 mm long block with a cut from x = 10 to `end`, right through."""
    return Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 10)), Feature("extrude", sketch_ref=0, value=5.0),
                     Feature("sketch", "C", sketch=rect(10, -1, end, 11)), Feature("extrude", sketch_ref=2, value=5.0, cut=True)])


def test_a_sliver_is_told_from_a_thin_plate():
    doc = slab(19.98)
    doc.rebuild()
    assert len(doc.part.solids()) == 2 and kernel.slivers(doc.part) == [1]
    doc = slab(19.8)
    doc.rebuild()
    assert len(doc.part.solids()) == 2 and kernel.slivers(doc.part) == []
    assert kernel.slivers(Box(100, 100, 0.03)) == []  # (all there is: foil, meant)


def test_a_bevel_that_does_not_fit_says_what_is_too_narrow():
    doc = slab(19.98)
    doc.features.append(Feature("chamfer", value=1.0, edges=[(20, 5, 5)]))
    doc.rebuild()
    assert "sliver only 0.02 mm thick" in doc.errors[4]
    doc = Document([Feature("sketch", "A", sketch=rect(0, 0, 20, 10)), Feature("extrude", sketch_ref=0, value=2.0),
                    Feature("chamfer", value=3.0, edges=[(10, 0, 2)])])
    doc.rebuild()
    assert "chamfer length is too large: a face beside the edge is only about 2 mm wide" == doc.errors[2]


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])

    def box(*a, **k):
        raise AssertionError(f"a message box: {a[2]}")
    monkeypatch.setattr(QMessageBox, "information", box)
    monkeypatch.setattr(QMessageBox, "warning", box)
    w = MainWindow()
    w.view.resize(1000, 700)
    return w


def test_a_cut_that_leaves_a_sliver_says_so(win):
    w = win
    w.doc = slab(19.98)
    del w.doc.features[3]
    w.rebuild()
    w._last_extrude = 5.0
    w.extrude_cut()
    assert w.picks.isHidden()  # (not while it is being set)
    w.tool_bar.finish()
    assert "sliver about 0.02 mm thick" in w.picks.text.text() and not w.picks._timer.isActive()
    w.picks.button.click()
    assert w._selected_bodies() == [1] and w.picks.isHidden()


def test_a_cut_that_leaves_none_says_nothing(win):
    w = win
    w.doc = slab(21)
    del w.doc.features[3]
    w.rebuild()
    w._last_extrude = 5.0
    w.extrude_cut()
    w.tool_bar.finish()
    assert w.picks.isHidden() and len(w.doc.part.solids()) == 1


# -- the offer
def test_a_mesh_of_many_faces_is_offered_simplified(win, tmp_path):
    w = win
    path = str(tmp_path / "ball.stl")
    export_stl(Sphere(20), path, tolerance=0.01, angular_tolerance=0.1)
    assert w.import_file(path)
    before = len(w.doc.part.faces())
    assert before > 1000 and "faces, which makes every change slower" in w.picks.text.text() and "0.05 mm" in w.picks.button.text()
    w.picks.button.click()
    assert w.tool_bar.active and len(w.doc.part.faces()) < before * 0.6
    w.tool_bar.finish()
    assert w.doc.features[0].imported["edit"]["simplify"] == 0.05
    assert w.doc.part.volume == pytest.approx(4 / 3 * np.pi * 20**3, rel=0.02)


def test_a_small_mesh_is_not(win, tmp_path):
    path = str(tmp_path / "box.stl")
    export_stl(Box(10, 10, 10), path)
    assert win.import_file(path) and win.picks.isHidden()


@pytest.mark.parametrize("size, within", [(1, 0.01), (30, 0.05), (60, 0.1), (100, 0.2), (3000, 0.5)])
def test_how_far_a_simplified_mesh_may_be_off(size, within):
    assert simplify_within(Box(size, size, size)) == within
