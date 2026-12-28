"""The licensing review (LICENSES.md, rcad.licenses): every package rCad needs, as installed, has been
reviewed with the licence it has now, and the only strong copyleft one is the sketch solver."""
import os

from rcad import licenses

HERE = os.path.dirname(os.path.abspath(__file__))


def test_every_dependency_is_reviewed_with_the_licence_it_has():
    found = licenses.dependencies()
    assert {"pyside6", "build123d", "numpy", "py-slvs", "pyopengl"} <= set(found)
    assert licenses.unreviewed(found) == [], "review these and add them to rcad/licenses.py and LICENSES.md"


def test_the_review_names_every_package_and_only_the_solver_is_gpl():
    with open(os.path.join(os.path.dirname(HERE), "LICENSES.md"), encoding="utf-8") as fh:
        text = fh.read().lower()
    found = licenses.dependencies()
    for k in found:
        assert k in text, f"{k} isn't in LICENSES.md"
    strong = [k for k in found if licenses.REVIEWED[k][1] == "strong copyleft"]
    assert strong == ["py-slvs"]


class Dist:
    def __init__(self, fields, classifiers=(), files=()):
        self._fields, self._classifiers, self.files = fields, list(classifiers), list(files)

    @property
    def metadata(self):
        outer = self

        class M:
            def get(self, k, default=None):
                return outer._fields.get(k, default)

            def get_all(self, k):
                return outer._classifiers if k == "Classifier" else None
        return M()


def test_how_a_licence_is_read_from_a_package():
    assert licenses.licence_of(Dist({"License-Expression": "MIT OR Apache-2.0"})) == "MIT OR Apache-2.0"
    assert licenses.licence_of(Dist({"License": "Gnu General Public License 3.0"})) == "GPL-3.0"
    assert licenses.licence_of(Dist({"License": "UNKNOWN"}, ["License :: OSI Approved :: ISC License (ISCL)"])) == "ISC"
    assert licenses.licence_of(Dist({}, ["License :: OSI Approved :: BSD License"])) == "BSD"
    assert licenses.licence_of(Dist({})) == "not stated"
    assert licenses.unreviewed({"someone-new": ("1.0", "MIT")}) == ["someone-new 1.0: MIT (not reviewed)"]
    assert licenses.unreviewed({"pyopengl": ("4.0.0", "BSD-3-Clause"), "cadquery-ocp-novtk": (
        "8.0.1.2.0", "Apache-2.0 AND LGPL-2.1-only WITH OCCT-exception-1.0")}) == []
    assert licenses.unreviewed({"py-slvs": ("2.0", "MIT")}) == ["py-slvs 2.0: MIT (reviewed as GPL-3.0)"]
