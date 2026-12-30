"""Installable builds: the licence texts a build carries (and the ones still missing, which stop a
release build), the launcher's self-test, the PyInstaller spec, and the About window."""
import importlib.util
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from rcad import about, licenses

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "packaging", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_build_carries_every_licence_text_it_can_and_names_the_rest(tmp_path):
    dest = str(tmp_path / "licenses")
    missing = licenses.collect(dest, ROOT)
    assert missing == []
    assert "OCCT-exception-1.0.txt" in os.listdir(os.path.join(dest, "cadquery-ocp-novtk"))
    assert "bd-materials-LICENSE.txt" in os.listdir(os.path.join(dest, "bd-materials"))
    assert "PyOpenGL-license.txt" in os.listdir(os.path.join(dest, "pyopengl"))
    with open(os.path.join(dest, "rcad", "LICENSE"), encoding="utf-8") as fh:
        assert "GNU GENERAL PUBLIC LICENSE" in fh.read(200)
    assert os.path.exists(os.path.join(dest, "rcad", "LICENSES.md"))
    assert "GPL-3.0.txt" in os.listdir(os.path.join(dest, "py-slvs"))  # (some of its wheels carry it too)
    assert sorted(os.listdir(os.path.join(dest, "pyside6"))) == ["GPL-3.0.txt", "LGPL-3.0-only.txt"]
    occ = sorted(os.listdir(os.path.join(dest, "cadquery-ocp-novtk")))
    assert "Apache-2.0.txt" in occ and "LGPL-2.1-only.txt" in occ and any(f.endswith(".json") for f in occ)
    assert any(f.startswith("build123d") and "LICENSE" in f for f in os.listdir(os.path.join(dest, "build123d")))
    with open(os.path.join(dest, "THIRD-PARTY.txt"), encoding="utf-8") as fh:
        table = fh.read()
    for k in licenses.dependencies():
        assert k in table
    with open(os.path.join(dest, "SOURCE.txt"), encoding="utf-8") as fh:
        source = fh.read()
    assert "py-slvs" in source and "github.com/fuste-r/rcad" in source and "OCCT" in source


def test_the_standard_texts_are_there_and_whole():
    for name, first in [("LGPL-3.0-only", "GNU LESSER GENERAL PUBLIC LICENSE"), ("LGPL-2.1-only", "GNU LESSER"),
                        ("Apache-2.0", "Apache License"), ("MPL-2.0", "Mozilla Public License")]:
        with open(os.path.join(ROOT, "packaging", "licenses", f"{name}.txt"), encoding="utf-8") as fh:
            text = fh.read()
        assert text.startswith(first) and len(text) > 5000


def test_a_release_build_stops_on_missing_licences(capsys, monkeypatch):
    build = load("build")
    assert build.check_licences(dev=False) == []  # (every text is there)
    monkeypatch.setitem(licenses.TEXTS, "pyopengl", ["No-such-licence"])
    problems = build.check_licences(dev=False)
    assert len(problems) == 1 and "No-such-licence" in problems[0]
    assert "A release build needs these settled first" in capsys.readouterr().out
    assert build.platform_name().count("-") >= 1 and build.version() == about.VERSION


def test_the_spec_keeps_the_libraries_apart():
    with open(os.path.join(ROOT, "packaging", "rcad.spec"), encoding="utf-8") as fh:
        spec = fh.read()
    compile(spec, "rcad.spec", "exec")
    assert "exclude_binaries=True" in spec and "COLLECT(" in spec and "launch.py" in spec


def test_the_launchers_self_test(tmp_path):
    launch = load("launch")
    launch.LOG = str(tmp_path / "log.txt")
    assert launch.self_test() == 0
    with open(launch.LOG, encoding="utf-8") as fh:
        assert fh.read().strip() == "rCad self-test: ok"


def test_the_about_window():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    w = MainWindow()
    words = about.text()
    assert "GNU General Public License" in words and "version 3 or (at your option) any later version" in words
    assert "SolveSpace" in words and "LGPL-2.1" in words
    assert about.licence_place().endswith("LICENSES.md")
    d = about.show_about(w)
    assert d.isVisible() and w.about_dialog is d
    assert "Licences…" in [b.text() for b in d.findChildren(QPushButton)]
    d.close()
