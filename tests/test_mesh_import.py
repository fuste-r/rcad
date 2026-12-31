"""3MF import, and what can be changed about an imported part: scale, a mesh simplified, its many-sided
holes made round, small holes and rounds taken away."""
import locale
import math
import zipfile

import numpy as np
import pytest
from build123d import (Align, Axis, Box, Compound, Cone, Cylinder, Pos, Rot, Sphere, export_step, export_stl, extrude, fillet,
                       make_face, Polyline)

from rcad import import_edit, imports, mesh
from rcad.kernel import Document, Feature
from rcad.units import UNITS

TETRA = ([(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)], [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])


def mesh_xml(pts, tris):
    return ("<mesh><vertices>" + "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in pts) + "</vertices><triangles>"
            + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris) + "</triangles></mesh>")


def write_3mf(path, resources, items, unit="millimeter"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                   'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-'
                   '3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="r0" Type="http://schemas.microsoft.'
                   'com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", f'<?xml version="1.0" encoding="UTF-8"?><model unit="{unit}" xml:lang="en-US" xmlns="http://'
                   f'schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>{resources}</resources>'
                   f'<build>{items}</build></model>')
    return str(path)


def body(d):
    return imports.shape_of(d)


def edited(d, **e):
    return {**d, "edit": e}


def count(shape, kind):
    return sum(f.geom_type.name == kind for f in shape.faces())


def stl(tmp_path, shape, tol=0.01, name="p.stl"):
    export_stl(shape, str(tmp_path / name), tolerance=tol, angular_tolerance=0.2)
    return imports.read(str(tmp_path / name))


# -- 3MF
def test_what_rcad_exports_comes_back(tmp_path):
    from test_bodies import _two_blocks
    from test_looks import RED, body as at
    doc = _two_blocks()
    right = at(doc, 50)
    doc.set_look(right, color=RED, alpha=0.5)
    doc.export(str(tmp_path / "parts.3mf"))
    was = locale.setlocale(locale.LC_ALL)
    d = imports.read(str(tmp_path / "parts.3mf"))
    assert locale.setlocale(locale.LC_ALL) == was
    assert d["format"] == "3mf" and d["bodies"] == 2 and body(d).volume == pytest.approx(2 * 4000)
    assert all(s.is_valid for s in body(d).solids())
    parts = imports.take_notes(d)["parts"]
    assert [p["name"] for p in parts] == ["Body 1", "Body 2"] and set(d) == {"name", "format", "bodies", "brep"}
    assert parts[right]["color"] == pytest.approx(RED, abs=0.01) and parts[right]["alpha"] == pytest.approx(0.5, abs=0.01)
    assert parts[1 - right]["color"] is None


def test_units_placing_and_objects_made_of_objects(tmp_path):
    m = mesh_xml(*TETRA)
    path = write_3mf(tmp_path / "a.3mf", f'<object id="1" name="tip" type="model">{m}</object>'
                     f'<object id="2" type="model"><components><component objectid="1"/>'
                     f'<component objectid="1" transform="0 1 0 -1 0 0 0 0 1 100 0 0"/></components></object>',
                     '<item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 5"/><item objectid="1" '
                     'transform="-1 0 0 0 1 0 0 0 1 -50 0 0"/>', unit="centimeter")
    d = imports.read(path)
    solids = body(d).solids()
    assert len(solids) == 3 and all(s.is_valid and s.volume == pytest.approx(1e6 / 6) for s in solids)
    boxes = sorted((tuple(round(v) for v in (*s.bounding_box().min, *s.bounding_box().max)) for s in solids))
    # the mirrored one; the placed one; the one turned a quarter about Z first, then moved (all in mm)
    assert boxes == [(-600, 0, 0, -500, 100, 100), (0, 0, 50, 100, 100, 150), (900, 0, 50, 1000, 100, 150)]


def test_what_isnt_a_part_is_left_out(tmp_path):
    whole, holed = mesh_xml(*TETRA), mesh_xml(TETRA[0], TETRA[1][:3])
    objects = (f'<object id="1" type="model">{whole}</object><object id="2" type="support">{whole}</object>'
               f'<object id="3" type="model" name="lid">{holed}</object>')
    d = imports.read(write_3mf(tmp_path / "a.3mf", objects, '<item objectid="1"/><item objectid="3"/>'))
    assert d["bodies"] == 1 and imports.take_notes(d) == {"left_out": 1}
    with pytest.raises(ValueError, match="b.3mf: lid isn't closed.*3 open edges"):
        imports.read(write_3mf(tmp_path / "b.3mf", objects, '<item objectid="3"/>'))
    with pytest.raises(ValueError, match="no parts on its plate"):
        imports.read(write_3mf(tmp_path / "c.3mf", objects, ""))
    (tmp_path / "junk.3mf").write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="junk.3mf couldn't be read as 3MF"):
        imports.read(str(tmp_path / "junk.3mf"))


def test_separate_pieces_and_hollows(tmp_path):
    two = stl(tmp_path, Compound([Box(10, 10, 10), Pos(30, 0, 0) * Box(10, 10, 10)]))
    assert two["bodies"] == 2 and all(s.is_valid for s in body(two).solids())
    hollow = stl(tmp_path, Box(20, 20, 20) - Box(5, 5, 5), name="h.stl")
    assert hollow["bodies"] == 1 and body(hollow).is_valid and body(hollow).volume == pytest.approx(8000 - 125)
    assert len(body(hollow).solids()[0].shells()) == 2


def test_a_mesh_of_too_many_triangles_is_simplified_as_it_is_read(tmp_path, monkeypatch):
    whole = stl(tmp_path, Sphere(10), 0.002)
    monkeypatch.setattr(imports, "MAX_TRIANGLES", 1500)
    less = imports.read(str(tmp_path / "p.stl"))
    n = len(body(less).faces())
    assert n <= 1500 < len(body(whole).faces()) and body(less).is_valid
    assert 0 < imports.take_notes(less)["simplified"] < 0.11
    assert body(less).volume == pytest.approx(body(whole).volume, rel=0.02)


# -- simplifying
def test_simplified_no_further_off_than_asked():
    shape = fillet((Box(40, 30, 10) - Cylinder(5, 10)).edges(), 1)
    v, t = shape.tessellate(0.003, 0.1)
    pts, tris = mesh.weld([tuple(p) for p in v], t)
    before = len(tris)
    for tol, share in ((0.02, 0.7), (0.2, 0.2)):
        p, q, worst = mesh.simplify(pts, tris, tol)
        assert 0 < worst <= tol and mesh.problem(q) is None and len(q) < share * before
        have = {tuple(x) for x in np.round(pts, 6)}
        assert all(tuple(x) in have for x in np.round(p, 6))  # the corners left haven't moved
        middles = p[q].mean(axis=1)  # and what is between them is within tol of the real shape
        off = [min(f.distance_to(tuple(m)) for f in [shape.shell() if hasattr(shape, "shell") else shape])
               for m in middles[::max(1, len(middles) // 60)]]
        assert max(off) <= 1.05 * tol + 0.003
    assert mesh.simplify(pts, tris, 0)[1].shape == tris.shape
    assert len(mesh.simplify(*map(np.array, TETRA), 100.0)[1]) == 4  # never to nothing


# -- the step's settings
def test_a_mesh_simplified_in_its_step_can_be_put_back(tmp_path):
    d = stl(tmp_path, Sphere(10), 0.005)
    doc = Document([Feature("import", "ball", imported=d)])
    doc.rebuild(0)
    n = len(doc.part.faces())
    d["edit"] = {"simplify": 0.2}
    doc.features[0].version += 1
    doc.rebuild()
    assert not doc.errors and len(doc.part.faces()) < n / 2 and doc.part.is_valid
    again = Document.from_dict(doc.to_dict())
    assert len(again.part.faces()) == len(doc.part.faces())
    assert again.features[0].label() == "Import p.stl (simplified within 0.2 mm)"
    del d["edit"]
    doc.features[0].version += 1
    doc.rebuild()
    assert len(doc.part.faces()) == n


def test_scale(tmp_path):
    d = edited(stl(tmp_path, Pos(10, 0, 0) * Box(2, 2, 2)), scale=25.4)
    assert body(d).volume == pytest.approx(8 * 25.4 ** 3) and body(d).center().X == pytest.approx(254)


def ring(r, n, h):
    return extrude(make_face(Polyline(*[(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n))
                                        for k in range(n)], close=True)), h)


@pytest.mark.parametrize("place", [Pos(0, 0, 0), Pos(103.7, -41.3, 7.1) * Rot(20, 35, 50)])
def test_many_sided_holes_and_pins_become_round(tmp_path, place):
    part = (Box(60, 30, 10) - Pos(-20, 0, 0) * Cylinder(4, 10) - Pos(0, 0, 5) * Cylinder(3, 8)  # through, blind
            + Pos(20, 0, 7) * Cylinder(5, 4) - Pos(10, 8, -5) * ring(2, 6, 10))  # a pin; a hexagon stays
    d = stl(tmp_path, place * part)
    assert count(body(d), "CYLINDER") == 0
    b = body(edited(d, round=True))
    assert b.is_valid and count(b, "CYLINDER") == 3 and count(b, "PLANE") == 6 + 1 + 1 + 6
    assert len(b.faces()) == 3 + 14  # (a part turned any way: its flat sides are single faces all the same)
    assert b.volume == pytest.approx(part.volume, rel=1e-5)
    simple = body(edited(d, round=True, simplify=0.3))  # (the two together: round holes even so)
    assert simple.is_valid and count(simple, "CYLINDER") == 3


def test_finely_drawn_and_tilted_with_rounded_edges(tmp_path):
    part = fillet(Box(60, 30, 10).edges(), 2) - Pos(-15, 0, 0) * Cylinder(4, 10) - Pos(15, 0, 0) * Cylinder(1.5, 10)
    export_stl(Pos(5, 5, 5) * Rot(10, 20, 30) * part, str(tmp_path / "m.stl"), tolerance=0.01, angular_tolerance=0.1)
    d = imports.read(str(tmp_path / "m.stl"))
    assert body(d).is_valid
    b = body(edited(d, round=True, simplify=0.05))
    assert b.is_valid and count(b, "CYLINDER") == 2 and len(b.faces()) < len(body(d).faces()) / 5
    filled = body(edited(d, round=True, simplify=0.05, holes=4))
    assert filled.is_valid and count(filled, "CYLINDER") == 1
    assert filled.volume - b.volume == pytest.approx(math.pi * 1.5 ** 2 * 10, rel=0.01)


def test_round_walls_that_meet(tmp_path):
    """A counterbore, a hole down a pin, a plain bar and a post between two plates."""
    bored = Box(30, 30, 10) - Cylinder(2, 10) - Pos(0, 0, 4) * Cylinder(4, 2)
    boss = Box(30, 30, 4) + Pos(0, 0, 6) * Cylinder(6, 8) - Pos(0, 0, 4) * Cylinder(3, 12)
    post = Box(30, 30, 4) + Pos(0, 0, 7) * Cylinder(4, 10) + Pos(0, 0, 14) * Box(30, 30, 4)
    for k, (part, n) in enumerate([(bored, 2), (boss, 2), (Cylinder(5, 20), 1), (post, 1)]):
        b = body(edited(stl(tmp_path, Rot(15, 25, 0) * part, name=f"{k}.stl"), round=True))
        assert b.is_valid and count(b, "CYLINDER") == n and len(b.faces()) == len(part.faces()), k
        assert b.volume == pytest.approx(part.volume, rel=1e-5)


def test_a_round_hole_in_a_mesh_can_then_be_worked_on(tmp_path):
    from rcad import refs
    d = edited(stl(tmp_path, Box(30, 30, 10) - Cylinder(4, 10)), round=True)
    doc = Document([Feature("import", "p", imported=d)])
    doc.rebuild(0)
    wall = next(f for f in doc.part.faces() if f.geom_type.name == "CYLINDER")
    doc.add(Feature("offset_face", value=-1.0, ref_sigs=[refs.face_signature(refs.Topology(doc.part), wall)]))
    doc.rebuild()
    assert not doc.errors and doc.part.volume == pytest.approx(9000 - math.pi * 25 * 10, rel=1e-4)


def step(tmp_path, shape):
    export_step(shape, str(tmp_path / "p.step"))
    return imports.read(str(tmp_path / "p.step"))


def test_small_holes_are_filled(tmp_path):
    plate = Box(60, 30, 10)
    drill = Pos(0, 0, -3) * (Pos(0, 0, 4) * Cylinder(1.5, 8) + Rot(180, 0, 0) * Pos(0, 0, 0.5) * Cone(1.5, 0, 1))
    bored = Cylinder(1.5, 10) + Pos(0, 0, 4) * Cylinder(3, 2)
    d = step(tmp_path, plate - Pos(-20, 0, 0) * Cylinder(5, 10) - Pos(-5, 0, 0) * drill - Pos(15, 0, 0) * bored)
    big = plate.volume - math.pi * 25 * 10
    assert body(edited(d, holes=6)).volume == pytest.approx(big)  # the wide hole stays
    assert len(body(edited(d, holes=6)).faces()) == 7
    only = body(edited(d, holes=3))  # the counterbore's head is wider: it stays
    assert only.is_valid and only.volume == pytest.approx(big - math.pi * 9 * 2)
    assert body(edited(d, holes=20)).volume == pytest.approx(plate.volume)
    assert body(edited(d, holes=1)).volume == pytest.approx(body(d).volume)


def test_a_hole_out_through_a_round_side_is_filled(tmp_path):
    bar = Cylinder(10, 40)
    d = step(tmp_path, bar - Rot(90, 0, 0) * Cylinder(2, 30) - Box(4, 40, 4).moved(Pos(0, 0, 15)))
    b = body(edited(d, holes=4))
    assert b.is_valid and count(b, "CYLINDER") == count(body(d), "CYLINDER") - 1
    assert b.volume == pytest.approx((bar - Box(4, 40, 4).moved(Pos(0, 0, 15))).volume, rel=1e-6)


def test_a_slots_ends_arent_holes(tmp_path):
    slot = Box(8, 4, 10) + Pos(4, 0, 0) * Cylinder(2, 10) + Pos(-4, 0, 0) * Cylinder(2, 10)
    d = step(tmp_path, Box(40, 30, 10) - slot)
    b = body(edited(d, holes=10, rounds=5))
    assert b.is_valid and b.volume == pytest.approx(body(d).volume)


def test_small_rounds_are_made_sharp(tmp_path):
    box = Box(40, 30, 10)
    upright = fillet(box.edges().filter_by(Axis.Z), 5)
    d = step(tmp_path, fillet(upright.faces().sort_by(Axis.Z)[-1].edges(), 1))
    assert body(edited(d, rounds=1)).volume == pytest.approx(upright.volume)  # the corners of 5 stay
    all_round = step(tmp_path, fillet(box.edges(), 1))
    sharp = body(edited(all_round, rounds=1))
    assert len(sharp.faces()) == 6 and sharp.volume == pytest.approx(box.volume)


def test_settings_from_a_file_are_checked():
    d = {"name": "p.step", "format": "step", "edit": {"scale": 0, "simplify": 1.0, "holes": "x", "rounds": -1, "odd": 3}}
    assert import_edit.settings(d) == import_edit.DEFAULTS
    d = {"name": "p.3mf", "format": "3mf", "edit": {"scale": 2, "round": True, "holes": 3.0}, "bodies": 2}
    assert imports.describe(d, UNITS["mm"]) == "Import p.3mf (2 bodies, × 2, holes made round, no holes to Ø 3 mm)"


# -- in the app
@pytest.fixture
def win(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    yield w
    assert app is not None


def test_import_and_edit_in_the_app(win, tmp_path):
    from test_bodies import _two_blocks
    from test_looks import RED, body as at
    doc = _two_blocks()
    right = at(doc, 50)
    doc.set_look(right, color=RED, name="Lid")
    doc.export(str(tmp_path / "parts.3mf"))
    assert win.import_file(str(tmp_path / "parts.3mf"))
    assert "Imported parts.3mf: 2 bodies." in win.statusBar().currentMessage()
    looks = win.doc.body_looks()
    assert [k for k, v in looks.items() if v["color"]] == [right] and looks[1 - right]["name"] == "Body 1"
    f = win.doc.features[-1]
    assert "parts" not in f.imported
    volume = win.doc.part.volume
    win._import_session(f)
    assert set(win.tool_bar.fields) >= {"scale", "simplify", "holes", "rounds"}
    win.tool_bar.fields["scale"].setText("3")
    assert win.doc.part.volume == pytest.approx(27 * volume)
    assert win.sessions._finish_session() and f.imported["edit"] == {"scale": 3.0}
    assert win.doc.body_looks()[right]["color"] == pytest.approx(RED, abs=0.01)  # its colour went with it
    win.undo()
    assert win.doc.part.volume == pytest.approx(volume) and "edit" not in win.doc.features[-1].imported


def test_cancelling_puts_the_part_back(win, tmp_path):
    export_step(Box(20, 20, 5) - Cylinder(2, 5), str(tmp_path / "p.step"))
    assert win.import_file(str(tmp_path / "p.step"))
    f, volume = win.doc.features[-1], win.doc.part.volume
    win._import_session(f)
    assert "simplify" not in win.tool_bar.fields  # not a mesh
    win.tool_bar.fields["holes"].setText("4")
    assert win.doc.part.volume == pytest.approx(2000)
    win._cancel_session()
    assert win.doc.part.volume == pytest.approx(volume) and "edit" not in f.imported


# -- holes that don't end square
UP = (Align.CENTER, Align.CENTER, Align.MIN)


def _tube(r, h, z):
    return Pos(0, 0, z) * Cylinder(r, h, align=UP)


def _cone(low, high, h, z):
    return Pos(0, 0, z) * Cone(low, high, h, align=UP)


BLOCK = Pos(0, 0, 5) * Box(40, 40, 10)
WEDGE = Pos(0, 0, 10) * Box(40, 40, 20) - Rot(0, 20, 0) * Pos(0, 0, 20) * Box(80, 80, 20)


@pytest.mark.parametrize("name, part", [
    ("chamfered", BLOCK - _tube(4, 10, 0) - _cone(5, 4, 1, 0) - _cone(4, 5, 1, 9)),
    ("countersunk", BLOCK - _tube(3, 10, 0) - _cone(3, 7, 4, 6)),
    ("drilled", BLOCK - _tube(3, 5, 5) - _cone(0, 3, 1.8, 3.2)),
    ("counterbored", BLOCK - _tube(3, 10, 0) - _tube(6, 4, 6) - _cone(6, 7, 1, 9)),
    ("on a slope", WEDGE - _tube(4, 40, 0)),
    ("countersunk below a slope", WEDGE - _tube(3, 40, 0) - _cone(5, 3, 2, 0)),
    ("pin", BLOCK + _tube(5, 7, 10) + _cone(5, 4, 1, 17)),
    ("pin cut on a slope", BLOCK + _tube(5, 30, 10) - Pos(0, 0, 20) * Rot(0, 20, 0) * Pos(0, 0, 20) * Box(80, 80, 40)),
])
def test_ends_that_arent_square(tmp_path, name, part):
    whole = Rot(15, 25, 40) * part
    for simplify in (0, 0.05):
        got = body(edited(stl(tmp_path, whole), round=True, simplify=simplify))
        assert got.is_valid and got.volume == pytest.approx(part.volume, rel=1e-5)
        for kind in ("CYLINDER", "CONE", "PLANE"):
            assert count(got, kind) == count(part, kind), kind


def test_what_only_bends_little_by_little_stays(tmp_path):
    for part in (BLOCK - Pos(0, 0, 10) * Sphere(6), fillet((BLOCK - _tube(4, 10, 0)).edges().filter_by(lambda e: e.geom_type.name == "CIRCLE"), 1)):
        d = stl(tmp_path, part)
        assert count(body(edited(d, round=True)), "PLANE") == len(body(d).faces())


def test_a_plate_full_of_holes_is_quick(tmp_path):
    import time
    from rcad import model_snap
    from rcad.sketch import SketchPlane
    plate = Pos(0, 0, 5) * Box(100, 100, 10) - [Pos(x * 18, y * 18, 5) * Cylinder(4, 10) for x in range(-2, 3) for y in range(-2, 3)]
    d = stl(tmp_path, plate)
    as_it_is = body(d)
    start = time.perf_counter()
    assert count(body(edited(d, round=True)), "CYLINDER") == 25
    rounded = time.perf_counter()
    m = model_snap.ModelEdges(as_it_is, SketchPlane((0, 0, 10), (1, 0, 0), (0, 0, 1)))
    assert len(m.rings) == 25 and rounded - start < 5 and time.perf_counter() - rounded < 3


# -- triangles that are only a line
def sliver_box(run: int = 1, off: float = 0.0):
    """A 10 mm box whose top front edge has `run` corners along it on the top's side only, closed up with
    triangles of no width (as programs write where one part of a mesh meets another's corner)."""
    pts = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 10), (10, 0, 10), (10, 10, 10), (0, 10, 10)]
    tris = [(0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (5, 6, 7)]
    along = [8 + k for k in range(run)]
    pts += [(10 * (k + 1) / (run + 1), off, 10) for k in range(run)]
    line = [4, *along, 5]
    tris += [(a, b, 7) for a, b in zip(line, line[1:])]  # the top, to each of them
    tris += [(4, b, a) for a, b in zip(line[1:], line[2:])]  # the slivers, a fan from the corner
    return np.array(pts, float), np.array(tris)


@pytest.mark.parametrize("run, off", [(1, 0.0), (1, 2e-6), (4, 0.0), (9, 0.0)])
def test_triangles_of_no_width_are_taken_out(run, off):
    pts, tris = sliver_box(run, off)
    assert mesh.problem(tris) is None and (mesh._heights(pts, tris)[0] < 1e-5).sum() == run
    p, t = mesh.without_slivers(pts, tris)
    assert mesh.problem(t) is None and mesh._heights(p, t)[0].min() > 0.1
    assert mesh.volume(p, t) == pytest.approx(1000, abs=1e-3)
    s, = mesh.solids(pts, tris)
    assert s.is_valid and s.volume == pytest.approx(1000, abs=1e-3) and len(s.faces()) == 6


def test_a_side_of_no_length_is_made_one_corner():
    pts, tris = sliver_box()
    pts[8] = (1e-7, 0, 10)  # all but on the corner beside it
    p, t = mesh.without_slivers(pts, tris)
    assert len(p) == 8 and len(t) == 12 and mesh.problem(t) is None


def test_a_mesh_without_slivers_is_left_alone():
    v, t = Box(10, 20, 30).tessellate(0.1)
    pts, tris = mesh.weld([tuple(p) for p in v], t)
    p, q = mesh.without_slivers(pts, tris)
    assert p is pts and q is tris


def test_a_file_with_slivers_imports_and_shows(tmp_path):
    pts, tris = sliver_box(3)
    path = write_3mf(tmp_path / "s.3mf", f'<object id="1" type="model">{mesh_xml(pts, tris)}</object>', '<item objectid="1"/>')
    d = imports.read(path)
    imports.take_notes(d)
    doc = Document([Feature("import", "S", imported=d), Feature("import", "S again", imported=d)])
    doc.rebuild()
    assert not doc.errors and doc.part.volume == pytest.approx(1000, abs=1e-3) and len(doc.mesh.faces) == 6


# -- faces and joins that don't work
def test_a_face_that_cannot_be_drawn_is_left_out(monkeypatch):
    from OCP.BRep import BRep_Tool
    from rcad import kernel
    real, box = BRep_Tool.Triangulation_s, Box(1, 2, 3)
    bad = box.faces()[2]
    monkeypatch.setattr(BRep_Tool, "Triangulation_s",
                        staticmethod(lambda f, *a: None if f.IsSame(bad.wrapped) else real(f, *a)))
    m = kernel.build_mesh(box)
    assert len(m.faces) == 5 and len(m.tris) == 10


def test_a_join_that_comes_out_as_scraps_is_not_taken(monkeypatch):
    from rcad import kernel
    a, b = Box(10, 10, 10).solid(), (Pos(5, 0, 0) * Box(10, 10, 10)).solid()
    assert kernel._fused([a, b])[0].volume == pytest.approx(1500)
    real, tries = type(a).fuse, []

    def scraps(self, *others, tol=None, **k):
        tries.append(tol)
        return Box(0.1, 0.1, 0.1) if tol is None else real(self, *others, tol=tol, **k)
    monkeypatch.setattr(type(a), "fuse", scraps)
    assert kernel._fused([a, b])[0].volume == pytest.approx(1500) and tries[0] is None and tries[-1]
    monkeypatch.setattr(type(a), "fuse", lambda self, *o, **k: Box(0.1, 0.1, 0.1))
    with pytest.raises(kernel.JoinError, match="couldn't be joined"):
        kernel._fused([a, b])
    # an import is kept beside what is there instead
    d = {"name": "b", "brep": imports.pack(b), "bodies": 1}
    doc = Document([Feature("import", "a", imported={"name": "a", "brep": imports.pack(a), "bodies": 1}), Feature("import", "b", imported=d)])
    doc.rebuild()
    assert not doc.errors and [round(s.volume) for s in doc.part.solids()] == [1000, 1000]
