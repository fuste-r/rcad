"""Push/pull on a curved face: dragging it (or the Push/Pull button) moves it out or in along its
normal everywhere, as an Offset face step; a round face can't be moved past its own axis."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import refs
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    sk = Sketch(standard_plane("XY"))
    sk.add_circle(sk.add_point(0, 0), 10)
    win.doc = Document([Feature("sketch", "S", sketch=sk), Feature("extrude", sketch_ref=0, value=20)])
    win.rebuild()
    monkeypatch.setattr(win.picks, "tell", lambda title, text, wrong=True: warnings.append(text))
    win.warnings = warnings
    return win


def _round_face(w):
    return next(i for i, f in enumerate(w.doc.mesh.faces) if f.normal is None)


def test_dragging_the_round_side_out_makes_an_offset_face_step(w, monkeypatch):
    v = w.view
    face = _round_face(w)
    monkeypatch.setattr(v, "model_point", lambda x, y: np.array([10.0, 0.0, 12.0]))
    st = v._curved_drag(face, 500, 350)
    assert st["normal"] == pytest.approx([1, 0, 0], abs=1e-6)  # out of the body, where the pointer is
    assert st["center"] == pytest.approx([10, 0, 12])
    some = next(iter(st["curved"]))
    vert = np.asarray(v.mesh.verts[some], float)
    assert st["curved"][some] @ (vert[:2].tolist() + [0]) > 9  # each outline point moves out along its own normal
    v._extrude_state, v._extrude_dist = st, 2.5
    v._finish_extrude()
    f = w.doc.features[-1]
    assert f.kind == "offset_face" and f.value == 2.5 and not w.doc.errors
    assert w.doc.part.volume == pytest.approx(math.pi * 12.5 ** 2 * 20, rel=1e-6)
    assert w._value_feature is f
    w.on_value_edit("extrude", -3.0)  # the size typed after the drag
    assert f.value == -3.0 and w.doc.part.volume == pytest.approx(math.pi * 7 ** 2 * 20, rel=1e-6)


def test_the_button_on_a_curved_face(w):
    w.view.sel_faces = {_round_face(w)}
    w.pushpull()
    bar = w.tool_bar
    assert bar.active and w.doc.features[-1].kind == "offset_face"
    next(iter(bar.fields.values())).setText("1")
    bar.finish()
    assert w.doc.part.volume == pytest.approx(math.pi * 11 ** 2 * 20, rel=1e-6)


def test_too_far_in_says_so_and_a_pushpull_step_wants_a_flat_face(w):
    face = _round_face(w)
    w.on_offset_commit(-12.0, face)
    assert w.doc.features[-1].kind == "extrude" and w.warnings and "shrink its radius (10 mm)" in w.warnings[-1]
    topo = refs.Topology(w.doc.part)
    sig = refs.face_signature(topo, w.doc.mesh._face_shapes[face])
    w.doc.features.append(Feature("pushpull", value=2, face=((10, 0, 10), (1, 0, 0)), ref_sigs=[sig]))
    w.doc.rebuild()
    assert 2 in w.doc.errors  # (a Push/Pull step only finds flat faces)


def test_a_hole_can_close_only_so_far():
    from build123d import Location, Solid
    block = Solid.make_box(40, 40, 10).cut(Solid.make_cylinder(5, 10).moved(Location((20, 20, 0))))
    hole = next(f for f in block.faces() if f.geom_type.name == "CYLINDER")
    sig = refs.face_signature(refs.Topology(block), hole)
    for value, ok in [(4.0, True), (5.0, False), (-3.0, True)]:  # out of the body: into the hole
        f = Feature("offset_face", value=value, ref_sigs=[sig])
        try:
            got = Document._offset_faces(block, f)
        except ValueError as e:
            assert not ok and "shrink its radius (5 mm)" in str(e)
            continue
        assert ok and got.volume == pytest.approx(40 * 40 * 10 - math.pi * (5 - value) ** 2 * 10, rel=1e-6)
