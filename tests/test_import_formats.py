"""Importing IGES and BREP solids, IGES surfaces stitched into solids, and STL meshes made solid."""
import math
import os
import struct

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from build123d import Box, Cylinder, Pos, Sphere, export_brep, export_stl
from OCP.IGESControl import IGESControl_Writer
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import imports
from rcad.kernel import Document, Feature

PLATE = Box(20, 10, 5) - Cylinder(3, 10)  # a plate with a round hole through it
VOLUME = 20 * 10 * 5 - math.pi * 9 * 5


def iges(tmp_path, shape, mode, name="p.igs"):
    w = IGESControl_Writer("MM", mode)  # 0: faces only, 1: solids
    w.AddShape(shape.wrapped)
    w.ComputeModel()
    w.Write(str(tmp_path / name))
    return str(tmp_path / name)


def body(d):
    return imports.unpack(d["brep"])


@pytest.mark.parametrize("mode", [0, 1])
def test_iges_solids_and_surfaces(tmp_path, mode):
    d = imports.read(iges(tmp_path, PLATE, mode))
    assert d["format"] == "iges" and d["bodies"] == 1
    assert body(d).volume == pytest.approx(VOLUME, rel=1e-6) and body(d).is_valid


def test_brep(tmp_path):
    export_brep(Pos(50, 0, 0) * PLATE, str(tmp_path / "p.brep"))
    d = imports.read(str(tmp_path / "p.brep"))
    assert d["format"] == "brep" and body(d).volume == pytest.approx(VOLUME)
    assert body(d).bounding_box().min.X == pytest.approx(40)


def test_stl_becomes_a_solid_with_flat_faces_merged(tmp_path):
    export_stl(PLATE, str(tmp_path / "p.stl"))
    d = imports.read(str(tmp_path / "p.stl"))
    b = body(d)
    assert d["format"] == "stl" and b.is_valid and len(b.solids()) == 1
    assert b.volume == pytest.approx(VOLUME, rel=1e-3)  # the hole is faceted
    flat = [f for f in b.faces() if f.geom_type.name == "PLANE" and abs(abs(f.normal_at().Z) - 1) < 1e-9]
    assert len(flat) == 2 and flat[0].area == pytest.approx(200 - math.pi * 9, rel=1e-3)  # top, bottom: one face each


def _ascii_stl(path, tris):
    lines = ["solid t"]
    for t in tris:
        lines += ["facet normal 0 0 0", "outer loop"] + [f"vertex {x} {y} {z}" for x, y, z in t] + ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid t"]))


TETRA = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]  # facing out


def test_stl_inside_out_open_and_too_big(tmp_path, monkeypatch):
    inside_out = tmp_path / "in.stl"
    _ascii_stl(inside_out, [[TETRA[i] for i in reversed(f)] for f in FACES])
    assert body(imports.read(str(inside_out))).volume == pytest.approx(1000 / 6)  # turned right side out
    holed = tmp_path / "open.stl"
    _ascii_stl(holed, [[TETRA[i] for i in f] for f in FACES[:3]])
    with pytest.raises(ValueError, match="isn't closed.*3 open edges"):
        imports.read(str(holed))
    monkeypatch.setattr(imports, "MAX_TRIANGLES", 3)
    with pytest.raises(ValueError, match="4 triangles: more than 3"):
        imports.read(str(inside_out))
    junk = tmp_path / "junk.stl"
    junk.write_bytes(b"\0" * 84)  # a binary STL header saying no triangles
    with pytest.raises(ValueError, match="couldn't be read as STL"):
        imports.read(str(junk))


def test_open_surfaces_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no solid bodies"):
        imports.read(iges(tmp_path, Box(10, 10, 10).faces()[0], 0))


def test_an_imported_mesh_is_a_step_to_build_on(tmp_path):
    export_stl(Sphere(10), str(tmp_path / "ball.stl"))
    doc = Document([Feature("import", "ball", imported=imports.read(str(tmp_path / "ball.stl")))])
    doc.rebuild(0)
    assert not doc.errors and doc.part.volume == pytest.approx(4 / 3 * math.pi * 1000, rel=0.02)
    assert imports.describe(doc.features[0].imported) == "Import ball.stl"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_import_in_the_app(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    assert w.import_file(iges(tmp_path, PLATE, 0, "plate.igs"))
    assert w.doc.features[-1].kind == "import" and w.doc.part.volume == pytest.approx(VOLUME, rel=1e-6)
    assert "Imported plate.igs: 1 body" in w.statusBar().currentMessage()
