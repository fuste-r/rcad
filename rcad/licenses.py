"""The licences of what rCad depends on, as installed: its requirements and everything they pull in
(found from the packages' own metadata), checked against the reviewed list below (LICENSES.md says
what each means for distributing rCad). A package that isn't on the list, or whose licence has
changed since it was reviewed, is reported, so a new dependency can't slip in unreviewed.

    python -m rcad.licenses          the table, and anything not reviewed (exit status 1 if so)

`collect` gathers the licence texts a distributed build has to carry (packaging/build.py calls it):
each package's own licence files, the standard texts for packages whose wheels don't include them,
a list of them all (THIRD-PARTY.txt) and where their source is (SOURCE.txt).
"""
from __future__ import annotations

import importlib.metadata as md
import os
import re
import shutil
import sys

# what rCad itself asks for (pyproject.toml's dependencies)
REQUIREMENTS = ["PySide6", "build123d", "PyOpenGL", "numpy", "py-slvs"]

# package -> (licence as reviewed (or a tuple of the ways its versions state it), what it means for a
# distributed rCad):
#   "permissive" (keep the notice), "weak copyleft" (LGPL/MPL: keep it replaceable, offer its source),
#   "strong copyleft" (GPL: the whole program, when distributed with it, under GPL-3.0-compatible terms)
REVIEWED = {
    "py-slvs": ("GPL-3.0", "strong copyleft"),
    "pyside6": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "shiboken6": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "pyside6-essentials": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "pyside6-addons": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "pyside6-pdf": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "pyside6-webengine": ("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "weak copyleft"),
    "certifi": ("MPL-2.0", "weak copyleft"),
    # (Apache-2.0 bindings around OpenCascade, LGPL-2.1 + exception; before 8.0.1.2 it named only the bindings' licence)
    "cadquery-ocp-novtk": (("Apache-2.0", "Apache-2.0 AND LGPL-2.1-only WITH OCCT-exception-1.0"), "weak copyleft"),
    "build123d": ("Apache-2.0", "permissive"),
    "cadquery-ocp-proxy": ("Apache-2.0", "permissive"),
    "ocp-gordon": ("Apache-2.0", "permissive"),
    "ocpsvg": ("Apache-2.0", "permissive"),
    "anytree": ("Apache-2.0", "permissive"),
    "asttokens": ("Apache-2.0", "permissive"),
    "requests": ("Apache-2.0", "permissive"),
    "threejs-materials": ("Apache-2.0", "permissive"),
    "packaging": ("Apache-2.0 OR BSD-2-Clause", "permissive"),
    "bd-materials": (("not stated", "Apache-2.0"), "permissive"),  # (0.2.4 states none; its repository and 0.2.6: Apache-2.0)
    "numpy": (("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
               "BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0"), "permissive"),  # (2.6 has no libdivide, the Zlib part)
    "pyopengl": (("BSD", "BSD-3-Clause"), "permissive"),  # (4.0.0 says which BSD; the terms are the same)
    "scipy": ("BSD", "permissive"),
    "scikit-learn": ("BSD-3-Clause", "permissive"),
    "sympy": ("BSD", "permissive"),
    "mpmath": ("BSD", "permissive"),
    "ipython": ("BSD-3-Clause", "permissive"),
    "ipython-pygments-lexers": (("BSD", "BSD-3-Clause"), "permissive"),
    "traitlets": ("BSD-3-Clause", "permissive"),
    "matplotlib-inline": ("BSD-3-Clause", "permissive"),
    "prompt-toolkit": ("BSD", "permissive"),
    "pygments": ("BSD-2-Clause", "permissive"),
    "decorator": ("BSD-2-Clause", "permissive"),
    "joblib": ("BSD-3-Clause", "permissive"),
    "threadpoolctl": ("BSD-3-Clause", "permissive"),
    "idna": ("BSD-3-Clause", "permissive"),
    "webcolors": ("BSD-3-Clause", "permissive"),
    "lib3mf": ("BSD", "permissive"),
    "py-lib3mf": ("BSD", "permissive"),
    "wrapt": ("BSD-2-Clause", "permissive"),
    "cloudpickle": ("BSD-3-Clause", "permissive"),
    "colorama": (("BSD", "BSD-3-Clause"), "permissive"),  # (its wheel says "BSD"; the text is BSD-3-Clause)
    "psutil": ("BSD-3-Clause", "permissive"),
    "pexpect": ("ISC", "permissive"),
    "ptyprocess": ("ISC", "permissive"),
    "pillow": ("MIT-CMU", "permissive"),
    "ezdxf": ("MIT", "permissive"),
    "fonttools": ("MIT", "permissive"),
    "svgpathtools": ("MIT", "permissive"),
    "svgelements": ("MIT", "permissive"),
    "svgwrite": ("MIT", "permissive"),
    "trianglesolver": ("MIT", "permissive"),
    "typing-extensions": ("PSF-2.0", "permissive"),
    "typing-inspect": ("MIT", "permissive"),
    "mypy-extensions": ("MIT", "permissive"),
    "marshmallow": ("MIT", "permissive"),
    "dataclasses-json": ("MIT", "permissive"),
    "deprecated": ("MIT", "permissive"),
    "pygltflib": ("MIT", "permissive"),
    "platformdirs": ("MIT", "permissive"),
    "charset-normalizer": ("MIT", "permissive"),
    "urllib3": ("MIT", "permissive"),
    "narwhals": ("MIT", "permissive"),
    "jedi": ("MIT", "permissive"),
    "parso": ("MIT", "permissive"),
    "executing": ("MIT", "permissive"),
    "pure-eval": ("MIT", "permissive"),
    "stack-data": ("MIT", "permissive"),
    "wcwidth": ("MIT", "permissive"),
    "pyparsing": ("MIT", "permissive"),
}

_WORDS = [  # how packages spell a licence in their metadata -> the SPDX-ish name used above
    (r"gnu general public license 3|gpl-?3|gplv3", "GPL-3.0"),
    (r"apache", "Apache-2.0"),
    (r"mozilla|mpl", "MPL-2.0"),
    (r"isc", "ISC"),
    (r"bsd.*3|3-clause", "BSD-3-Clause"),
    (r"bsd.*2|2-clause", "BSD-2-Clause"),
    (r"bsd", "BSD"),
    (r"mit", "MIT"),
]


def key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def licence_of(dist) -> str:
    """A package's licence: its SPDX expression when it gives one, else worked out from its licence
    field or classifiers; "not stated" when it says nothing."""
    m = dist.metadata
    expr = (m.get("License-Expression") or "").strip()
    if expr:
        return expr
    text = (m.get("License") or "").strip()
    first = text.splitlines()[0].strip() if text else ""
    classes = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
    for said in ([first] if first and len(first) < 80 and first.upper() != "UNKNOWN" else []) + classes:
        if re.fullmatch(r"[A-Za-z0-9.+-]+( (AND|OR|WITH) [A-Za-z0-9.+-]+)*", said) and "-" in said:
            return said  # (already an SPDX expression)
        for pattern, name in _WORDS:
            if re.search(pattern, said, re.I):
                return name
    return _licence_file(dist)


_FILES = [("apache license", "Apache-2.0"), ("mit license", "MIT"), ("permission is hereby granted, free of charge", "MIT"),
          ("gnu general public license", "GPL"), ("gnu lesser general public license", "LGPL"),
          ("redistribution and use in source and binary forms", "BSD")]


def _licence_file(dist) -> str:
    """The licence a package's LICENSE file names (when its metadata says nothing), or "not stated"."""
    for f in dist.files or []:
        name = f.name.lower()
        if name.startswith(("license", "licence", "copying")):
            try:
                text = f.locate().read_text(encoding="utf-8", errors="replace").lower()
            except OSError:
                continue
            for words, lic in sorted(_FILES, key=lambda wl: text.find(wl[0]) if wl[0] in text else 1e9):
                if words in text:
                    return lic
    return "not stated"


def _requires(dist) -> list[str]:
    out = []
    for r in dist.requires or []:
        name, _sep, marker = r.partition(";")
        if "extra ==" in marker:
            continue
        if marker.strip():
            try:
                from packaging.markers import Marker
                if not Marker(marker).evaluate():
                    continue
            except Exception:
                pass
        out.append(re.split(r"[\s\[<>=!~(]", name.strip(), maxsplit=1)[0])
    return out


def dependencies(roots=REQUIREMENTS) -> dict[str, tuple[str, str]]:
    """{package: (version, licence)} for roots and everything they need, as installed."""
    found: dict[str, tuple[str, str]] = {}
    todo = list(roots)
    while todo:
        name = todo.pop()
        k = key(name)
        if k in found:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue  # (not installed here: e.g. a backport for older Pythons)
        found[k] = (dist.version, licence_of(dist))
        todo += _requires(dist)
    return found


def reviewed_as(k: str) -> tuple[str, ...]:
    """The ways package k's licence may be stated, as reviewed."""
    lic = REVIEWED[k][0]
    return lic if isinstance(lic, tuple) else (lic,)


def unreviewed(found: dict | None = None) -> list[str]:
    """What isn't on the reviewed list, or has a licence other than the one reviewed."""
    found = dependencies() if found is None else found
    out = []
    for k, (version, lic) in sorted(found.items()):
        if k not in REVIEWED:
            out.append(f"{k} {version}: {lic} (not reviewed)")
        elif lic not in reviewed_as(k):
            out.append(f"{k} {version}: {lic} (reviewed as {' or '.join(reviewed_as(k))})")
    return out


# licence texts (in packaging/licenses, or rCad's own LICENSE for the GPL-3.0) for packages whose wheels
# carry none; a text that isn't there is reported as missing, and a release build stops
TEXTS = {
    "py-slvs": ["GPL-3.0"],
    "pyside6": ["LGPL-3.0-only", "GPL-3.0"],
    "shiboken6": ["LGPL-3.0-only", "GPL-3.0"],
    "pyside6-essentials": ["LGPL-3.0-only", "GPL-3.0"],
    "pyside6-addons": ["LGPL-3.0-only", "GPL-3.0"],
    "pyside6-pdf": ["LGPL-3.0-only", "GPL-3.0"],
    "pyside6-webengine": ["LGPL-3.0-only", "GPL-3.0"],
    # OCP's bindings are Apache-2.0; the OpenCascade inside is LGPL-2.1 with the Open CASCADE exception
    "cadquery-ocp-novtk": ["Apache-2.0", "LGPL-2.1-only", "OCCT-exception-1.0"],
    "cadquery-ocp-proxy": ["Apache-2.0"],
    "bd-materials": ["bd-materials-LICENSE"],  # (Apache-2.0, from its repository)
    "pyopengl": ["PyOpenGL-license"],  # (BSD, from its source distribution)
}
SOURCES = {  # where the source of the copyleft parts is
    "rcad": "https://github.com/fuste-r/rcad (the tag or commit this build was made from)",
    "py-slvs": "https://pypi.org/project/py-slvs/ (source distribution); SolveSpace: https://github.com/solvespace/solvespace",
    "pyside6": "https://code.qt.io/cgit/pyside/pyside-setup.git (tag of the same version); Qt: https://download.qt.io/official_releases/qt/",
    "cadquery-ocp-novtk": "OCP: https://github.com/CadQuery/OCP; OpenCascade: https://github.com/Open-Cascade-SAS/OCCT (the version in this list)",
    "certifi": "https://github.com/certifi/python-certifi",
}
_FILE_WORDS = ("license", "licence", "copying", "notice", "authors")


def _is_licence_file(path: str) -> bool:
    name = os.path.basename(path).lower()
    return name.startswith(_FILE_WORDS) or "/licenses/" in path.replace(os.sep, "/").lower()


def collect(dest: str, root: str, found: dict | None = None) -> list[str]:
    """Put the licence texts of rCad and everything it ships with into folder dest (made if need be):
    rcad/ (its LICENSE and LICENSES.md), a folder per package with its licence files (or the standard
    texts from TEXTS), the OpenCascade wheel's bill of materials, THIRD-PARTY.txt and SOURCE.txt.
    root is rCad's source folder (LICENSE, LICENSES.md, packaging/licenses). Returns what is missing:
    packages without a licence text, and texts not found."""
    found = dependencies() if found is None else found
    texts = os.path.join(root, "packaging", "licenses")
    missing = []
    os.makedirs(os.path.join(dest, "rcad"), exist_ok=True)
    for name in ("LICENSE", "LICENSES.md"):
        shutil.copyfile(os.path.join(root, name), os.path.join(dest, "rcad", name))
    for k, (version, lic) in sorted(found.items()):
        folder = os.path.join(dest, k)
        os.makedirs(folder, exist_ok=True)
        dist = md.distribution(k)
        copied = 0
        for f in dist.files or []:
            rel = str(f)
            if not _is_licence_file(rel) or rel.endswith((".py", ".pyc")):
                continue
            src = f.locate()
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(folder, rel.replace("/", "__")))
                copied += 1
        for f in dist.files or []:  # (the OpenCascade wheel's list of the native libraries in it)
            if "/sboms/" in str(f).replace(os.sep, "/") and os.path.isfile(f.locate()):
                shutil.copyfile(f.locate(), os.path.join(folder, os.path.basename(str(f))))
        for text in TEXTS.get(k, []):
            src = os.path.join(root, "LICENSE") if text == "GPL-3.0" else os.path.join(texts, f"{text}.txt")
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(folder, f"{text}.txt"))
                copied += 1
            else:
                missing.append(f"{k}: the {text} text (put it in packaging/licenses/{text}.txt)")
        if not copied and not TEXTS.get(k):
            missing.append(f"{k} {version}: no licence text at all ({lic})")
    rows = [f"{'Package':<26}{'Version':<14}{'Kind':<17}Licence", "-" * 90]
    for k, (version, lic) in sorted(found.items(), key=lambda kv: (REVIEWED.get(kv[0], ("", "~"))[1], kv[0])):
        rows.append(f"{k:<26}{version:<14}{REVIEWED.get(k, ('', 'NOT REVIEWED'))[1]:<17}{lic}")
    with open(os.path.join(dest, "THIRD-PARTY.txt"), "w", encoding="utf-8") as fh:
        fh.write("rCad is free software under the GNU General Public License, version 3 or later (rcad/LICENSE).\n"
                 "It ships with the packages below; each folder here holds the licence texts of one of them.\n"
                 "rcad/LICENSES.md explains what they mean for passing rCad on.\n\n" + "\n".join(rows) + "\n")
    lines = ["Where the source of rCad and of its copyleft parts is (GPL-3.0 section 6, LGPL):", ""]
    for k, where in SOURCES.items():
        version = "" if k == "rcad" else found.get(k, ("?",))[0]
        lines.append(f"{k} {version}".rstrip() + f": {where}")
    lines += ["", "Builds are published next to the source they were made from (the same tag), which is how",
              "the source is offered. The libraries Qt and OpenCascade are kept as separate files in this",
              "folder build, so they can be replaced with other builds of the same versions."]
    with open(os.path.join(dest, "SOURCE.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return missing


def main() -> int:
    found = dependencies()
    width = max(map(len, found)) + 2
    for k, (version, lic) in sorted(found.items(), key=lambda kv: (REVIEWED.get(kv[0], ("", "~"))[1], kv[0])):
        kind = REVIEWED.get(k, ("", "NOT REVIEWED"))[1]
        print(f"{k:<{width}}{version:<14}{kind:<17}{lic}")
    missing = unreviewed(found)
    if missing:
        print("\nTo review (and add to rcad/licenses.py and LICENSES.md):")
        print("\n".join("  " + m for m in missing))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
