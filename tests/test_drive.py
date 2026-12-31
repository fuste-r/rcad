"""Driving joints: a hinge moved through its range with a slider, played to and fro, and swept for
the positions where bodies overlap; ✓ keeps where it was left, ✕ puts it back."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Align, Box, Pos
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import drive, imports, refs
from rcad.construction import new_axis
from rcad.kernel import Document, Feature
from rcad.refs import Topology, edge_signature

A = (Align.CENTER, Align.CENTER, Align.MIN)


def comp(name, shape):
    return Feature("component", name, imported={"name": name, "format": "step", "bodies": 1,
                                                "brep": imports.pack(shape)})


def arm_on_base(lo=-90.0, hi=90.0):
    """An arm standing on a base, hinged about the arm's bottom edge at y = -5: tipped one way it
    lies down over the base, the other way it digs into it."""
    doc = Document([comp("base", Box(40, 40, 10, align=A)), comp("arm", Pos(0, 0, 10) * Box(10, 10, 50, align=A))])
    doc.rebuild()
    e = min(doc.part.edges(), key=lambda e: np.linalg.norm(np.subtract(tuple(e @ 0.5), (0, -5, 10))))
    doc.features.append(Feature("axis", "Pivot", datum=new_axis("edge"), ref_sigs=[edge_signature(Topology(doc.part), e)]))
    solids = doc.part.solids()
    arm = max(range(2), key=lambda k: solids[k].bounding_box().size.Z)
    doc.features.append(Feature("joint", ref_sigs=[refs.body_signature(solids[arm])],
                                joint={"type": "hinge", "parent": refs.body_signature(solids[1 - arm]),
                                       "lo_angle": lo, "hi_angle": hi}, datum_ref=2))
    doc.rebuild()
    assert not doc.errors, doc.errors
    return doc, arm


def test_which_joint_and_how_far_it_goes():
    doc, arm = arm_on_base()
    assert drive.movable_joints(doc) == [3]
    assert drive.joint_body(doc, 3) == arm
    assert drive.joint_for(doc, arm) == 3 and drive.joint_for(doc, None) == 3 and drive.joint_for(doc, 1 - arm) == 3
    assert drive.dofs(doc.features[3]) == ["turn"]
    assert drive.joint_range(doc, 3, "turn") == (-90.0, 90.0)
    doc.features[3].joint.update(lo_angle=None, hi_angle=None)
    assert drive.joint_range(doc, 3, "turn") == (-180.0, 180.0)
    lo, hi = drive.joint_range(doc, 3, "slide")  # (without limits: half the model's size each way)
    assert lo == -hi and hi >= 10 and hi % 10 == 0
    assert drive.positions(-90, 90, 4) == [-90, -45, 0, 45, 90]


def test_a_sweep_finds_where_the_bodies_overlap_and_puts_the_joint_back():
    doc, arm = arm_on_base()
    doc.features[3].angle, doc.features[3].version = 0.0, doc.features[3].version + 1
    doc.rebuild()
    samples = drive.sweep(doc, 3, "turn", [-90, -45, 0, 45, 90])
    assert [v for v, _f in samples] == [-90, -45, 0, 45, 90]
    hits = [v for v, found in samples if found]
    assert hits and (all(v > 0 for v in hits) or all(v < 0 for v in hits))  # one way only
    assert 0 not in hits and len(hits) == 2
    assert doc.features[3].angle == 0.0 and not doc.errors  # put back
    names = {arm: "Arm", 1 - arm: "Base"}
    words = drive.overlap_report(samples, names, "turn")
    assert len(words) == 1 and "overlap at" in words[0] and "most:" in words[0]
    a, b = sorted(hits)
    assert f"{a:g}° to {b:g}°" in words[0]
    # past its limits: the joint can't go there
    words = drive.overlap_report(drive.sweep(doc, 3, "turn", [0, 120]), names, "turn")
    assert words == ["The joint can't go to 120°"]


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    monkeypatch.setattr(win.picks, "tell", lambda title, text, wrong=True: said.append(text))
    win.said = said
    return win


def test_driving_with_the_slider_playing_and_sweeping(w):
    w.doc, arm = arm_on_base()
    w.rebuild()
    w.select_bodies([arm])
    assert w.drive_joint()
    bar = w.tool_bar
    assert "turn" in bar.sliders and {"play", "sweep"} <= set(bar.buttons)
    f = w.doc.features[3]
    s = bar.sliders["turn"]
    assert s.value() == s.maximum() // 2  # 0° is the middle of -90 to 90
    s.setValue(s.maximum())  # all the way: 90°
    assert f.angle == pytest.approx(90.0) and bar.fields["turn"].value() == pytest.approx(90.0)
    QApplication.processEvents()
    overlapping_at_90 = bool(w.drive_tool.overlaps)
    bar.set_values({"turn": -90.0})  # typed: the slider follows
    assert s.value() == 0 and f.angle == pytest.approx(-90.0)
    QApplication.processEvents()
    assert bool(w.drive_tool.overlaps) != overlapping_at_90  # (one way it digs in, the other it lies down)
    # play: a few frames move it on from -90, turning back at the end
    w.drive_tool.toggle_play()
    assert w.drive_tool.timer.isActive() and bar.buttons["play"].property("label") == "⏸ Stop"
    for _ in range(3):
        w.drive_tool._tick()
    assert f.angle == pytest.approx(-90.0 + 3 * 180.0 / 60)
    w.drive_tool.toggle_play()
    assert not w.drive_tool.timer.isActive() and bar.buttons["play"].property("label") == "▶ Play"
    # sweep: says where they overlap, and leaves the joint where it was
    lines = w.drive_tool.run_sweep()
    assert lines[0].startswith("Turning -90° to 90°:") and "overlap at" in lines[1]
    assert w.said and "overlap at" in w.said[-1]
    assert f.angle == pytest.approx(-81.0)
    # ✓ keeps it there, one undo step back to where it was
    bar.set_values({"turn": 30.0})
    bar.finish()
    assert f.angle == pytest.approx(30.0) and w._session is None and not w.drive_tool.timer.isActive()
    w.undo()
    assert w.doc.features[3].angle == pytest.approx(0.0)


def test_cancel_puts_it_back_and_nothing_to_drive_says_so(w):
    w.doc, arm = arm_on_base()
    w.rebuild()
    assert w.drive_joint()
    w.tool_bar.set_values({"turn": 45.0})
    w.drive_tool.toggle_play()
    w.tool_bar.cancel()
    assert w.doc.features[3].angle == 0.0 and not w.drive_tool.timer.isActive()
    w.drive_tool._tick()  # (a late frame does nothing)
    assert w.doc.features[3].angle == 0.0
    w.doc = Document([comp("base", Box(40, 40, 10, align=A))])
    w.doc.rebuild()
    assert not w.drive_joint()
    assert "No joint turns or slides" in w.statusBar().currentMessage()
