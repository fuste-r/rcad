"""File → Open recent: the projects opened or saved lately, newest first, kept between runs.

An object of its own (MainWindow.recent) that reaches the window through `win`."""
from __future__ import annotations

import json
import os

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMenu

from . import icons

MOST = 10  # how many are kept


def recent_projects() -> list[str]:
    """The projects' paths, newest first."""
    try:
        saved = json.loads(str(QSettings("rcad", "rcad").value("recent_projects", "[]")))
    except ValueError:
        return []
    return [p for p in saved if isinstance(p, str)][:MOST] if isinstance(saved, list) else []


def _keep(paths: list[str]):
    QSettings("rcad", "rcad").setValue("recent_projects", json.dumps(paths[:MOST]))


def _same(a: str, b: str) -> bool:
    return os.path.normcase(a) == os.path.normcase(b)


def note_project(path: str):
    """Put a project at the top of the list."""
    path = os.path.abspath(path)
    _keep([path] + [p for p in recent_projects() if not _same(p, path)])


def folder_label(path: str) -> str:
    """The folder a project is in, with the home folder as ~."""
    folder, home = os.path.dirname(path), os.path.expanduser("~")
    return "~" + folder[len(home):] if folder == home or folder.startswith(home + os.sep) else folder


class RecentProjects:
    """The menu (see the module's docstring)."""

    def __init__(self, win, before):
        """`before`: the File menu's action it goes above."""
        self.win = win
        file_menu = win.ribbon.file_menu
        self.menu = QMenu("Open recent", file_menu)
        self.menu.setIcon(icons.icon("open"))
        self.menu.setToolTipsVisible(True)
        file_menu.insertMenu(before, self.menu)
        file_menu.aboutToShow.connect(self.fill_menu)

    def fill_menu(self):
        """List the projects but the one open now; one that isn't there (deleted, or on a drive that
        is not plugged in) is greyed out."""
        self.menu.clear()
        here = os.path.abspath(self.win.path) if self.win.path else ""
        paths = [p for p in recent_projects() if not _same(p, here)]
        self.menu.setEnabled(bool(paths))
        for n, path in enumerate(paths, 1):
            there = os.path.isfile(path)
            text = f"{os.path.basename(path)}  ({folder_label(path)})".replace("&", "&&")
            a = self.menu.addAction(f"&{n % 10}  {text}" + ("" if there else "  not found"))
            a.setToolTip(path)
            a.setEnabled(there)
            a.triggered.connect(lambda _=False, p=path: self.win.open_project(p))
        if paths:
            self.menu.addSeparator()
            self.menu.addAction("Clear list").triggered.connect(lambda _=False: _keep([]))
