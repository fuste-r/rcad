"""Sheet metal: a plate from a sketch's outline, flanges bent up or down on its straight edges round
the bend radius, and the flat pattern (with the bend allowance) saved as DXF with its bend lines."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from build123d import Circle, Pos, Rectangle
from PySide6.QtWidgets import QApplication

from rcad import sheet_metal as sm
from rcad.kernel import Document, Feature
from rcad.sketch import Sketch, standard_plane


def sheet(t=2.0, r=2.0, k=0.44, flanges=(), relief=None):
    return {"t": t, "r": r, "k": k, "flanges": [dict(f) for f in flanges], **({"relief": relief} if relief else {})}


def test_a_plate_with_a_flange_each_way():
    face = Rectangle(100, 60).face()
    s = sheet(flanges=[{"at": [50, 0], "length": 20, "angle": 90, "up": True},
                       {"at": [-50, 0], "length": 15, "angle": 90, "up": False}])
    solid = sm.build(face, s)
    bb = solid.bounding_box()
    # the bends stand r + t outside the outline; up: t + r + 20 above, down: r + 15 below
    assert (bb.min.X, bb.max.X) == pytest.approx((-54, 54)) and (bb.min.Z, bb.max.Z) == pytest.approx((-17, 24))
    quarter = math.pi / 4 * (4 ** 2 - 2 ** 2) * 60  # (a 90° bend's volume: a quarter ring, 60 long)
    assert solid.volume == pytest.approx(100 * 60 * 2 + 2 * quarter + (20 + 15) * 2 * 60, rel=1e-6)
    assert solid.is_valid


def test_bends_at_any_angle_and_without_a_radius():
    face = Rectangle(40, 40).face()
    s = sheet(t=1.0, r=0.0, flanges=[{"at": [20, 0], "length": 10, "angle": 45, "up": True}])
    solid = sm.build(face, s)
    # a sharp 45° bend: the flange leans out, the inside of its far end t + 10 sin 45° up
    assert solid.bounding_box().max.Z == pytest.approx(1 + 10 * math.sin(math.radians(45)), abs=1e-6)
    with pytest.raises(ValueError, match="same edge"):
        sm.build(face, sheet(flanges=[{"at": [20, 0], "length": 5, "angle": 90}, {"at": [20, 1], "length": 5, "angle": 90}]))
    with pytest.raises(ValueError, match="thickness"):
        sm.build(face, sheet(t=0))
    with pytest.raises(ValueError, match="between 0° and 180°"):
        sm.build(face, sheet(flanges=[{"at": [20, 0], "length": 5, "angle": 200}]))


def test_the_flat_pattern_and_its_dxf(tmp_path):
    face = Rectangle(100, 60).face()
    s = sheet(flanges=[{"at": [50, 0], "length": 20, "angle": 90, "up": True},
                       {"at": [-50, 0], "length": 15, "angle": 90, "up": False}])
    flat = sm.flat_pattern(face, s)
    ba = math.radians(90) * (2 + 0.44 * 2)
    assert flat["size"] == pytest.approx((100 + 2 * ba + 20 + 15, 60))
    assert len(flat["outline"]) == 1 and len(flat["outline"][0]) == 4  # (one rectangle)
    assert len(flat["bends"]) == 4
    xs = sorted(round(float(a[0]), 6) for a, _b, _up, _ang in flat["bends"])
    assert xs == pytest.approx([-50 - ba, -50, 50, 50 + ba])
    # a hole in the plate stays a hole in the blank
    holed = Rectangle(100, 60).face() - Pos(20, 0) * Circle(5).face()
    assert len(sm.flat_pattern(holed, s)["outline"]) == 2
    path = str(tmp_path / "flat.dxf")
    sm.write_dxf(path, flat)
    import ezdxf
    d = ezdxf.readfile(path)
    msp = d.modelspace()
    assert len(msp.query('LWPOLYLINE[layer=="CUT"]')) == 1 and len(msp.query('LINE[layer=="BEND"]')) == 4
    assert {t.dxf.text for t in msp.query("TEXT")} == {"UP 90°", "DOWN 90°"}


def plate_doc():
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 80, 50)
    doc = Document([Feature("sketch", sketch=sk)])
    doc.rebuild()
    return doc


def test_a_step_in_the_history():
    doc = plate_doc()
    doc.add(Feature("sheet", "Bracket", sketch_ref=0, sheet=sheet(flanges=[{"at": [40, 0], "length": 10, "angle": 90}])))
    doc.rebuild()
    assert not doc.errors, doc.errors
    assert doc.part.bounding_box().max.Z == pytest.approx(2 + 2 + 10)
    assert "Sheet metal (2 mm thick, bend R2 mm, 1 flange) of #0" in doc.features[1].label()
    again = Document.from_dict(doc.to_dict())
    again.rebuild()
    assert again.features[1].sheet == doc.features[1].sheet and not again.errors
    # it follows the sketch: a longer plate, its flange still on the front edge
    doc.features[0].sketch.points[1] = (100.0, 0.0)
    doc.features[0].sketch.points[2] = (100.0, 50.0)
    doc.rebuild(0)
    assert not doc.errors, doc.errors
    flat = doc.flat_pattern(1)
    assert flat["size"][0] == pytest.approx(100)


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    win.doc = plate_doc()
    win.rebuild()
    return win


def test_making_flanging_and_unfolding_in_the_window(w, tmp_path):
    assert w.sheet_metal()
    bar = w.tool_bar
    bar.set_values({"t": 1.5, "r": 1.0})
    bar.finish()
    f = w.doc.features[1]
    assert f.kind == "sheet" and f.sheet["t"] == 1.5 and not w.doc.errors
    assert w.doc.part.bounding_box().max.Z == pytest.approx(1.5)
    # flanges on two edges: the front (y 0) and the right (x 80), picked as the plate's top edges
    assert w.add_flange([(40, 0, 1.5), (80, 25, 1.5)])
    bar.set_values({"length": 12.0, "way": "down"})
    assert len(f.sheet["flanges"]) == 2 and all(not fl["up"] and fl["length"] == 12 for fl in f.sheet["flanges"])
    bar.finish()
    assert not w.doc.errors, w.doc.errors
    assert w.doc.part.bounding_box().min.Z == pytest.approx(-(1.0 + 12.0))
    # ✕ takes the new flanges away again; one already on an edge isn't added twice
    assert w.add_flange([(0, 25, 0)])
    assert len(f.sheet["flanges"]) == 3
    bar.cancel()
    assert len(w.doc.features[1].sheet["flanges"]) == 2
    assert not w.add_flange([(40, 60, 9)]) and "Pick straight edges" in w.statusBar().currentMessage()
    # an edge with a flange: that flange is changed (here given a hem, then put back with ✕)
    assert w.add_flange([(40, 0, 0)]) and w.tool_bar.choices["then"][1].current == "none"
    assert not w.tool_bar.fields["gap"].isVisibleTo(w.tool_bar)
    w.tool_bar.set_values({"then": "hem", "gap": 1.0, "then_length": 6.0})
    assert w.doc.features[1].sheet["flanges"][0]["more"] == [{"kind": "hem", "way": "same", "length": 6.0, "gap": 1.0}]
    assert w.tool_bar.fields["gap"].isVisibleTo(w.tool_bar) and len(w.doc.features[1].sheet["flanges"]) == 2
    w.tool_bar.cancel()
    assert "more" not in w.doc.features[1].sheet["flanges"][0]
    # one undo step each
    w.undo()
    assert w.doc.features[1].sheet["flanges"] == []
    w.redo()
    path = w.save_flat_pattern(str(tmp_path / "bracket.dxf"))
    assert path and os.path.getsize(path) > 0 and "2 bends" in w.statusBar().currentMessage()
    # editing the step from the history
    w.sheet_tool.session(w.doc.features[1], "Edit sheet metal", new=False)
    bar.set_values({"t": 3.0})
    bar.finish()
    assert w.doc.features[1].sheet["t"] == 3.0 and len(w.doc.features[1].sheet["flanges"]) == 2


def outline():
    """An 80 × 50 plate from (0, 0)."""
    return (Pos(40, 25) * Rectangle(80, 50)).faces()[0]


def test_hems_jogs_and_flanges_on_a_flange():
    face = outline()
    t, rm = 2.0, 3.0  # (bend radius 2: its middle 3 from its axis)
    hem = sheet(k=0.5, flanges=[{"at": [40, 0], "length": 20, "angle": 90, "up": True,
                                 "more": [{"kind": "hem", "length": 8, "gap": 2, "way": "same"}]}])
    b = sm.build(face, hem)
    # the plate, the bend, the flange, the hem's half turn (radius 1, middle 2) and its 8
    assert b.volume == pytest.approx(80 * 50 * t + 80 * t * (math.pi / 2 * rm + 20 + math.pi * 2 + 8), rel=1e-6)
    flat = sm.flat_pattern(face, hem)
    assert flat["size"][1] == pytest.approx(50 + math.pi / 2 * 3 + 20 + math.pi * 2 + 8)  # (K 0.5: the middle)
    assert len(flat["bends"]) == 4 and [up for _a, _b, up, _ang in flat["bends"]] == [True] * 4
    lip = sheet(flanges=[{"at": [40, 0], "length": 20, "angle": 90, "up": True,
                          "more": [{"kind": "flange", "length": 10, "angle": 90, "way": "same"}]}])
    bb = sm.build(face, lip).bounding_box()
    assert bb.max.Z == pytest.approx(t + 2 + 20 + 2 + t)  # (a lip over the plate at the top of the wall)
    jog = sheet(flanges=[{"at": [40, 0], "length": 15, "angle": 90, "up": False,
                          "more": [{"kind": "jog", "offset": 10, "length": 10, "angle": 90, "way": "back"}]}])
    b = sm.build(face, jog)
    assert b.is_valid and len(b.solids()) == 1
    with pytest.raises(ValueError, match="too small"):
        sm.build(face, sheet(flanges=[{"at": [40, 0], "length": 5, "more": [{"kind": "jog", "offset": 1}]}]))
    with pytest.raises(ValueError, match="gap above 0"):
        sm.check(sheet(flanges=[{"at": [40, 0], "length": 5, "more": [{"kind": "hem", "gap": 0}]}]))


def test_corner_reliefs_where_flanges_meet():
    face = outline()
    four = [{"at": at, "length": 15, "angle": 90, "up": True} for at in ([40, 0], [80, 25], [40, 50], [0, 25])]
    plain = sm.build(face, sheet(flanges=four))
    for shape in ("square", "round"):
        s = sheet(flanges=four, relief={"shape": shape, "size": 0})
        b = sm.build(face, s)
        assert b.is_valid and len(b.solids()) == 1 and b.volume < plain.volume
        flat = sm.flat_pattern(face, s)
        assert len(flat["outline"]) == 1  # (one blank)
    # square, as big as the bend (r + t = 4): the plate loses 4 × 4 at each corner and each flange 2 × 4 of its run
    s = sheet(flanges=four, relief={"shape": "square", "size": 0})
    middle = (math.pi / 2 * 3 + 15) * 2.0  # (a flange's section's area: its middle's length × t)
    lost = 4 * (16 * 2.0) + 8 * 4 * middle
    assert sm.build(face, s).volume == pytest.approx(plain.volume - lost, rel=1e-6)
    with pytest.raises(ValueError, match="too big"):
        sm.build(face, sheet(flanges=four, relief={"shape": "round", "size": 30}))


def test_the_flat_pattern_on_a_drawing_sheet(w):
    assert w.sheet_metal()
    w.tool_bar.finish()
    assert w.add_flange([(40, 0, 2)])
    w.tool_bar.set_values({"length": 10.0})
    w.tool_bar.finish()
    dlg = w.open_drawing()
    assert dlg.flat_box.isEnabled() and not dlg.flat_box.isChecked()
    dlg.flat_box.setChecked(True)
    assert dlg.working[dlg.current]["flat"] is True and w.doc.drawings
    flat = next(v for v in dlg.sheet.views if v.name == "flat")
    assert flat.label == "Flat pattern" and len(flat.hidden) == 2  # (one bend: its two lines)
    assert any(t[2] == "UP 90°" for t in dlg.sheet.texts)
    w_, h_ = w.doc.flat_pattern(1)["size"]
    assert flat.box[2] - flat.box[0] == pytest.approx(w_) and flat.box[3] - flat.box[1] == pytest.approx(h_)
    dlg.close()


def test_a_flange_on_part_of_its_edge_with_bend_reliefs():
    face = outline()
    fl = {"at": [40, 0], "length": 15, "angle": 90, "up": True, "from": 10, "to": 20}
    none = sm.build(face, {**sheet(k=0.5, flanges=[fl]), "bend_relief": {"shape": "none"}})
    # the plate, and the flange over 50 of the 80 (its section: its middle's length × t)
    assert none.volume == pytest.approx(80 * 50 * 2 + (math.pi / 2 * 3 + 15) * 2 * 50, rel=1e-6)
    square = sm.build(face, sheet(k=0.5, flanges=[fl]))  # (square reliefs unless said: t wide, r + t deep)
    assert square.volume == pytest.approx(none.volume - 2 * (2 * 4 * 2), rel=1e-6)
    rnd = sm.build(face, {**sheet(k=0.5, flanges=[fl]), "bend_relief": {"shape": "round", "size": 3}})
    assert none.volume - 2 * 3 * 4 * 2 < rnd.volume < none.volume
    flat = sm.flat_pattern(face, sheet(k=0.5, flanges=[fl]))
    assert len(flat["outline"]) == 1 and len(flat["outline"][0]) == 12  # (the strip, and a slot either side)
    a, b, _up, _ang = flat["bends"][0]
    assert sorted([a[0], b[0]]) == pytest.approx([10, 60])
    with pytest.raises(ValueError, match="none of its edge"):
        sm.build(face, sheet(flanges=[{**fl, "from": 50, "to": 40}]))


def test_tabs_off_a_flanges_side_edges():
    face = outline()
    wall = {"at": [40, 0], "length": 20, "angle": 90, "up": True, "from": 10, "to": 10,
            "tabs": [{"end": "start", "length": 8, "angle": 90}, {"end": "end", "length": 8, "angle": 90}]}
    plain = sm.build(face, sheet(k=0.5, flanges=[{k: v for k, v in wall.items() if k != "tabs"}]))
    b = sm.build(face, sheet(k=0.5, flanges=[wall]))
    tab = (math.pi / 2 * 3 + 8) * 2 * 20  # (each tab's section × the wall's flat height)
    assert b.is_valid and len(b.solids()) == 1 and b.volume == pytest.approx(plain.volume + 2 * tab, rel=1e-6)
    bb = b.bounding_box()
    assert bb.min.Y == pytest.approx(-4) and (bb.min.X, bb.max.X) == pytest.approx((0, 80))  # (bent in, over the plate)
    out = sm.build(face, sheet(flanges=[{**wall, "tabs": [{"end": "start", "length": 8, "inward": False}]}]))
    assert out.bounding_box().min.Y < -10  # (bent out)
    flat = sm.flat_pattern(face, sheet(k=0.5, flanges=[wall]))
    assert len(flat["bends"]) == 6 and len(flat["outline"]) == 1
    width = flat["size"][0]
    reach = math.pi / 2 * 3 + 8  # (each tab unrolled out from the wall's end, 10 in from the plate's)
    assert width == pytest.approx(80 + 2 * (reach - 10))
    with pytest.raises(ValueError, match="flat parts"):
        sm.check(sheet(flanges=[{**wall, "tabs": [{"end": "start", "leg": 3}]}]))


def test_insets_and_tabs_in_the_window(w):
    assert w.sheet_metal()
    w.tool_bar.finish()
    assert w.add_flange([(40, 0, 2)])
    bar = w.tool_bar
    assert not bar.fields["tab_length"].isVisibleTo(bar)
    bar.set_values({"length": 15.0, "from": 10.0, "to": 10.0, "tabs": "both", "tab_length": 6.0})
    fl = w.doc.features[1].sheet["flanges"][0]
    assert fl["from"] == fl["to"] == 10 and [tab["end"] for tab in fl["tabs"]] == ["start", "end"]
    assert all(tab["inward"] and tab["length"] == 6 for tab in fl["tabs"]) and bar.fields["tab_length"].isVisibleTo(bar)
    bar.finish()
    assert not w.doc.errors, w.doc.errors
    # the plate's bend reliefs: round, 3 wide
    w.sheet_tool.session(w.doc.features[1], "Edit sheet metal", new=False)
    bar.set_values({"bend_relief": "round", "bend_relief_size": 3.0})
    bar.finish()
    assert w.doc.features[1].sheet["bend_relief"] == {"shape": "round", "size": 3.0} and not w.doc.errors
    # changed back to the whole edge, no tabs: the keys go
    assert w.add_flange([(40, 0, 0)])
    bar.set_values({"from": 0.0, "to": 0.0, "tabs": "none"})
    bar.finish()
    assert set(w.doc.features[1].sheet["flanges"][0]) == {"at", "length", "angle", "up"}
