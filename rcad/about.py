"""ℹ About: rCad's version and licence, the libraries it is built on with theirs and where their source
is, and where the full licence texts are (the licenses folder of an installed build, or LICENSES.md
beside the source)."""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

PARTS = [  # (what, used for, licence, source)
    ("Qt 6 / Qt for Python (PySide6)", "the windows", "LGPL-3.0", "https://code.qt.io/cgit/pyside/pyside-setup.git"),
    ("Open CASCADE Technology", "the solid modelling", "LGPL-2.1 with the Open CASCADE exception",
     "https://github.com/Open-Cascade-SAS/OCCT"),
    ("SolveSpace (libslvs)", "solving sketches", "GPL-3.0", "https://github.com/solvespace/solvespace"),
    ("build123d, OCP", "modelling in Python", "Apache-2.0", "https://github.com/gumyr/build123d"),
]
SOURCE = "https://github.com/fuste-r/rcad"


def version() -> str:
    try:
        from importlib.metadata import version as v
        return v("rcad")
    except Exception:
        return "0.1.0"


def licence_place() -> str | None:
    """The folder of licence texts in an installed build, or LICENSES.md beside the source."""
    if getattr(sys, "frozen", False):
        folder = os.path.join(os.path.dirname(sys.executable), "licenses")
        return folder if os.path.isdir(folder) else None
    md = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "LICENSES.md")
    return md if os.path.exists(md) else None


def text() -> str:
    rows = "".join(f"<tr><td>{what}</td><td>{use}</td><td>{lic}</td><td><a href='{src}'>source</a></td></tr>"
                   for what, use, lic, src in PARTS)
    return (f"<h3>rCad {version()}</h3>"
            "<p>A small parametric 3D CAD program.</p>"
            "<p>rCad is free software: you can share it and change it under the terms of the GNU General Public "
            "License, version 3 or (at your option) any later version. It comes with <b>no warranty</b>. "
            f"Source: <a href='{SOURCE}'>{SOURCE}</a></p>"
            "<p>It is built on:</p>"
            f"<table cellspacing='4'>{rows}</table>"
            "<p>and other packages under permissive licences (Apache-2.0, BSD, MIT, ISC, PSF, MPL-2.0); "
            "their full licence texts are with rCad (Licences… below).</p>")


def show_about(win) -> QDialog:
    d = QDialog(win)
    d.setWindowTitle("About rCad")
    lay = QVBoxLayout(d)
    label = QLabel(text(), d)
    label.setTextFormat(Qt.RichText)
    label.setOpenExternalLinks(True)
    label.setWordWrap(True)
    lay.addWidget(label)
    row = QHBoxLayout()
    place = licence_place()
    if place is not None:
        b = QPushButton("Licences…", d)
        b.setToolTip(place)
        b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(place)))
        row.addWidget(b)
    row.addStretch(1)
    close = QPushButton("Close", d)
    close.clicked.connect(d.close)
    row.addWidget(close)
    lay.addLayout(row)
    d.resize(560, 360)
    d.show()
    win.about_dialog = d
    return d
