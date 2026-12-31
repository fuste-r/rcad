import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from build123d import Box, Cylinder, Pos, Unit, export_step
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import holes, imports
from rcad.app import MainWindow
from rcad.kernel import Document, Feature
from rcad.worker import Builder, apply_result

from test_holes import plate

PLATE = 40 * 30 * 10
TOP = (0.0, 0.0, 1.0)


@pytest.fixture
def two_bodies(tmp_path):
    """A STEP file with a 10 mm cube and a Ø10 x 10 cylinder, away from the test plate."""
    path = tmp_path / "parts.step"
    export_step(Pos(100, 0, 5) * Box(10, 10, 10) + Pos(130, 0, 5) * Cylinder(5, 10), str(path))
    return str(path)


PARTS = 1000 + math.pi * 25 * 10


def test_reading_a_step_file(two_bodies, tmp_path):
    d = imports.read(two_bodies)
    assert d["name"] == "parts.step" and d["bodies"] == 2 and d["format"] == "step"
    assert imports.unpack(d["brep"]).volume == pytest.approx(PARTS)
    inches = tmp_path / "inches.step"
    export_step(Box(1, 1, 1), str(inches), unit=Unit.IN)  # a 1 x 1 x 1 inch cube: read back in mm
    assert imports.unpack(imports.read(str(inches))["brep"]).volume == pytest.approx(25.4 ** 3, rel=1e-6)


def test_what_cant_be_imported(tmp_path):
    with pytest.raises(ValueError, match="only STEP, IGES, BREP, STL or 3MF"):
        imports.read(str(tmp_path / "part.obj"))
    junk = tmp_path / "junk.step"
    junk.write_text("not a step file")
    with pytest.raises(ValueError, match="couldn't be read|no solid"):
        imports.read(str(junk))
    sheet = tmp_path / "sheet.step"
    export_step(Box(10, 10, 10).faces()[0], str(sheet))  # a surface, no solid
    with pytest.raises(ValueError, match="no solid bodies"):
        imports.read(str(sheet))


def test_an_import_is_a_step_others_build_on(two_bodies):
    doc = plate()
    doc.features.append(Feature("import", "parts", imported=imports.read(two_bodies)))
    h = holes.new_hole("M3", "plain")
    doc.features.append(Feature("hole", face=((100.0, 0.0, 10.0), TOP), hole=h))  # into the imported cube
    doc.rebuild(0)
    assert doc.errors == {} and len(doc.part.solids()) == 3
    assert doc.part.volume == pytest.approx(PLATE + PARTS - math.pi * 1.7 ** 2 * 10)
    assert doc.features[2].label() == "Import parts.step (2 bodies)"
    doc.set_rollback(2)  # rolled back above it: only the plate
    doc.rebuild(0)
    assert doc.part.volume == pytest.approx(PLATE)


def test_it_is_kept_in_the_project_and_the_worker_builds_it(two_bodies, tmp_path):
    doc = plate()
    doc.features.append(Feature("import", "parts", imported=imports.read(two_bodies)))
    doc.rebuild(0)
    project = tmp_path / "p.rcad"
    doc.save(str(project))
    os.remove(two_bodies)  # the original file is gone: the project doesn't need it
    loaded = Document.load(str(project))
    assert loaded.errors == {} and loaded.part.volume == pytest.approx(PLATE + PARTS)
    again = Document.from_dict(loaded.to_dict(), rebuild=False)
    apply_result(again, Builder().rebuild(again.to_dict()))
    assert again.errors == {} and again.part.volume == pytest.approx(PLATE + PARTS)


# -- in the app

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_import_in_the_app(qapp, monkeypatch, two_bodies, tmp_path):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    w = MainWindow()
    monkeypatch.setattr(w.picks, "tell", lambda title, text, wrong=True: warned.append(text))
    w.doc = plate()
    w.rebuild()
    w.refresh()
    assert w.import_file(two_bodies)
    assert w.features.item(2).text() == "parts · Import parts.step (2 bodies)"
    assert w.doc.part.volume == pytest.approx(PLATE + PARTS) and w.dirty
    assert w.statusBar().currentMessage() == "Imported parts.step: 2 bodies."
    w.edit_feature(w.features.item(2))
    assert w.tool_bar.active and "simplify" not in w.tool_bar.fields  # its scale and what to take away; it's no mesh
    w._cancel_session()
    w.undo()
    assert len(w.doc.features) == 2
    bad = tmp_path / "junk.step"
    bad.write_text("nonsense")
    assert not w.import_file(str(bad)) and warned and len(w.doc.features) == 2
    assert any(a.toolTip().startswith("Import") and a.shortcut().toString() == "Ctrl+I" for a in w.actions())
