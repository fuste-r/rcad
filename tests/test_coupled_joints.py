"""Joints that move with another: two gears (one turns the other, the other way round and slower by
their ratio), a rack and pinion (turning the pinion slides the rack), and a screw (a cylindrical
joint that slides as it turns). Driving the first moves the rest."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Pos
from PySide6.QtWidgets import QApplication

from rcad import drive, imports, refs
from rcad.construction import new_axis
from rcad.kernel import Document, Feature
from rcad.refs import Topology, edge_signature

A = (Align.CENTER, Align.CENTER, Align.MIN)


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def gear(x, r):
    """A disc with a tooth (a block on its rim at +X), so its turn shows."""
    return Pos(x, 0, 10) * (Cylinder(r, 5, align=A) + Pos(r, 0, 0) * Box(4, 2, 5, align=A))


def body_at(doc, x, y):
    """The body whose middle is nearest (x, y)."""
    solids = doc.part.solids()
    return min(range(len(solids)), key=lambda k: np.hypot(solids[k].center().X - x, solids[k].center().Y - y))


def round_axis(doc, name, x, y, z):
    """An axis through the round edge nearest (x, y, z)."""
    e = min((e for e in doc.part.edges() if refs._circle(e) is not None),
            key=lambda e: np.linalg.norm(np.subtract(refs._circle(e)[0], (x, y, z))))
    doc.features.append(Feature("axis", name, datum=new_axis("round"), ref_sigs=[edge_signature(Topology(doc.part), e)]))
    doc.rebuild()
    assert not doc.errors, doc.errors
    return len(doc.features) - 1


def joint(doc, body, kind, axis, **more):
    solids = doc.part.solids()
    doc.features.append(Feature("joint", ref_sigs=[refs.body_signature(solids[body])], datum_ref=axis,
                                joint={"type": kind, "parent": None, **more.pop("joint", {})}, **more))
    doc.rebuild()
    return len(doc.features) - 1


def tooth_angle(doc, x0):
    """Where the gear about x = x0 has turned its tooth to (degrees, from +X)."""
    solids = [s for s in doc.part.solids() if abs(s.center().Z - 12.5) < 1]
    s = min(solids, key=lambda s: abs(s.center().X - x0) + abs(s.center().Y))
    c = np.asarray(tuple(s.center()), float)
    return np.degrees(np.arctan2(c[1], c[0] - x0))


def geared():
    """Plate, a big gear (r 20) at x = 0 and a small one (r 10) at x = 30 beside it."""
    doc = Document([comp("plate", Box(100, 60, 10, align=A)), comp("big", gear(0, 20)), comp("small", gear(30, 10))])
    doc.rebuild()
    a1 = round_axis(doc, "Big axle", 0, 0, 10)
    a2 = round_axis(doc, "Small axle", 30, 0, 10)
    big = joint(doc, body_at(doc, 0, 0), "hinge", a1)
    small = joint(doc, body_at(doc, 30, 0), "hinge", a2, joint={"couple": "gear", "follows": big, "ratio": -2.0})
    assert not doc.errors, doc.errors
    return doc, big, small


def test_gears_turn_together_the_other_way_round():
    doc, big, small = geared()
    small_start = tooth_angle(doc, 30)
    doc.features[big].angle = 30.0
    doc.features[big].version += 1
    doc.rebuild()
    assert not doc.errors, doc.errors
    assert doc.features[small].angle == pytest.approx(-60.0)  # (worked out, and kept in the step)
    assert tooth_angle(doc, 30) - small_start == pytest.approx(-60.0, abs=0.5)
    assert f"geared to #{big} (× -2)" in doc.features[small].label()
    # the small one can't be driven by itself; driving the big one moves it too
    assert drive.dofs(doc.features[small]) == [] and drive.movable_joints(doc) == [big]
    assert drive.followers(doc, big) == [small]
    # saved and read back
    again = Document.from_dict(doc.to_dict())
    again.rebuild()
    assert again.features[small].joint["couple"] == "gear" and again.features[small].angle == pytest.approx(-60)


def test_the_joint_it_follows_moves_with_the_history():
    doc, big, small = geared()
    assert big in doc.uses(small)
    assert doc.move_check(small, big) is not None  # (it has to stay after the joint it follows)
    doc.delete(big)
    assert doc.features[small - 1].joint["follows"] == -1
    doc.rebuild()
    assert "the joint it follows is gone" in doc.errors[small - 1]


def test_a_rack_and_pinion_and_a_screw():
    # a pinion (r 10) on an axle and a rack beside it that slides along X (its long edge)
    doc = Document([comp("plate", Box(100, 60, 10, align=A)), comp("pinion", gear(0, 10)),
                    comp("rack", Pos(0, -14, 10) * Box(60, 6, 5, align=A))])
    doc.rebuild()
    ax = round_axis(doc, "Axle", 0, 0, 10)
    e = min(doc.part.edges(), key=lambda e: np.linalg.norm(np.subtract(tuple(e @ 0.5), (0, -17, 10))))
    doc.features.append(Feature("axis", "Track", datum=new_axis("edge"), ref_sigs=[edge_signature(Topology(doc.part), e)]))
    doc.rebuild()
    track = len(doc.features) - 1
    pinion = joint(doc, body_at(doc, 0, 0), "hinge", ax)
    rack = joint(doc, body_at(doc, 0, -14), "slider", track, joint={"couple": "rack", "follows": pinion,
                                                                     "ratio": 2 * np.pi * 10})
    assert not doc.errors, doc.errors
    rack_body = lambda: next(s for s in doc.part.solids() if abs(s.volume - 1800) < 1)
    x0 = rack_body().center().X
    doc.features[pinion].angle = 90.0  # a quarter turn: a quarter of the pitch circle along
    doc.features[pinion].version += 1
    doc.rebuild()
    assert not doc.errors, doc.errors
    moved = rack_body().center().X - x0
    assert abs(moved) == pytest.approx(np.pi * 10 / 2, abs=1e-3)
    assert drive.derived(doc.features[rack]) == {"slide"}
    # the other way round: the rack slid by hand turns the pinion
    doc.features[rack].joint.pop("couple")
    doc.features[rack].joint.pop("follows")
    doc.features[pinion].joint.update(couple="rack", follows=rack, ratio=2 * np.pi * 10)
    doc.features[pinion].angle = 0.0
    doc.features[rack].value = np.pi * 10  # half the pitch circle: half a turn
    doc.features[rack].version += 1
    order = list(range(len(doc.features)))
    order[pinion], order[rack] = rack, pinion  # (the rack first now)
    doc.reorder(order)
    doc.rebuild()
    assert not doc.errors, doc.errors
    assert doc.features[rack].angle == pytest.approx(180.0)
    # a screw: a cylindrical joint sliding 2 mm a turn along its own axis
    doc2 = Document([comp("plate", Box(60, 60, 10, align=A)), comp("bolt", Pos(0, 0, 10) * Cylinder(4, 30, align=A))])
    doc2.rebuild()
    bolt_axis = round_axis(doc2, "Bolt", 0, 0, 40)
    bolt_k = min(range(2), key=lambda k: doc2.part.solids()[k].volume)
    z0 = doc2.part.solids()[bolt_k].center().Z
    screw = joint(doc2, bolt_k, "cylindrical", bolt_axis, angle=720.0, joint={"couple": "screw", "ratio": 2.0})
    assert not doc2.errors, doc2.errors
    bolt = min(doc2.part.solids(), key=lambda s: s.volume)
    assert abs(bolt.center().Z - z0) == pytest.approx(4.0, abs=1e-3)  # two turns: 4 mm
    assert drive.dofs(doc2.features[screw]) == ["turn"] and "screw, 2 mm a turn" in doc2.features[screw].label()
    # a screw must be cylindrical
    doc2.features[screw].joint["type"] = "hinge"
    doc2.features[screw].version += 1
    doc2.rebuild()
    assert "cylindrical" in doc2.errors[screw]


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    return win


def test_coupling_in_the_joint_bar_and_driving(w):
    w.doc, big, small = geared()
    f = w.doc.features[small]
    f.joint.pop("couple"), f.joint.pop("follows"), f.joint.pop("ratio")
    f.angle = 0.0
    f.version += 1
    w.rebuild()
    w.assembly._joint_session(f, "Edit joint", new=False)
    bar = w.tool_bar
    assert not bar.fields["ratio"].isVisibleTo(bar) and bar.fields["angle"].isVisibleTo(bar)
    bar.set_values({"couple": "gear"})
    assert bar.choices["follows"][1].current == str(big) or f.joint["follows"] == big
    bar.set_values({"ratio": -0.5})
    assert f.joint == {**f.joint, "couple": "gear", "follows": big, "ratio": -0.5}
    assert not bar.fields["angle"].isVisibleTo(bar)  # (its turn follows the big gear's)
    bar.finish()
    assert not w.doc.errors
    # ▶ Drive the big gear: the small one turns with it, the other way and half as far
    w.select_bodies([body_at(w.doc, 0, 0)])
    assert w.drive_joint()
    bar.set_values({"turn": 40.0})
    assert w.doc.features[small].angle == pytest.approx(-20.0)
    bar.cancel()
    assert w.doc.features[big].angle == 0.0 and w.doc.features[small].angle == pytest.approx(0.0)
    # a coupled joint alone can't be driven
    w.select_bodies([body_at(w.doc, 30, 0)])
    assert w.drive_joint() and w.drive_tool.index == big  # (its leader's, which moves it)
    bar.cancel()
