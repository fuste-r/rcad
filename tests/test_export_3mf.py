import zipfile

import pytest
from build123d import Mesher

from test_bodies import _two_blocks
from test_looks import RED, body


def read(path):
    return sorted(Mesher().read(str(path)), key=lambda s: s.label)


def test_each_body_is_its_own_object_with_its_name_and_colour(tmp_path):
    doc = _two_blocks()
    right = body(doc, 50)
    doc.set_look(right, color=RED, alpha=0.5)
    path = tmp_path / "parts.3mf"
    doc.export(str(path))
    parts = read(path)
    assert [p.label for p in parts] == ["Body 1", "Body 2"]
    assert all(p.volume == pytest.approx(20 * 20 * 10) and p.is_valid for p in parts)
    coloured = parts[right]
    assert tuple(round(c, 2) for c in coloured.color) == (1.0, 0.0, 0.0, 0.5)
    assert parts[1 - right].color is None  # no colour given: the slicer's own
    assert coloured.center().X == pytest.approx(50)  # in place, in millimetres
    assert 'unit="millimeter"' in zipfile.ZipFile(path).read("3D/3dmodel.model").decode()
    assert not list(tmp_path.glob("*.tmp*"))


def test_nothing_to_export(tmp_path):
    from rcad.kernel import Document
    with pytest.raises(ValueError, match="Nothing"):
        Document().export(str(tmp_path / "x.3mf"))


def test_curved_bodies_come_out_closed(tmp_path):
    import math
    from test_holes import drill, plate
    doc = plate()
    drill(doc)
    doc.export(str(tmp_path / "plate.3mf"))
    (part,) = read(tmp_path / "plate.3mf")
    assert part.is_valid and part.volume == pytest.approx(40 * 30 * 10 - math.pi * 1.7 ** 2 * 10, rel=1e-3)


def test_exporting_leaves_the_locale_as_it_was(tmp_path):
    """lib3mf sets the locale to "C" (then text read without an encoding fails): it is put back."""
    import locale
    from test_holes import drill, plate
    doc = plate()
    drill(doc)
    was = locale.setlocale(locale.LC_ALL)
    doc.export(str(tmp_path / "plate.3mf"))
    assert locale.setlocale(locale.LC_ALL) == was
