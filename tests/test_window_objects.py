"""The model tools, the selection and the tool settings bar are objects of their own (like the sketch
editor and the assembly): they reach the window through `win`, and the window's commands of theirs are
one-line calls to them."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from rcad.kernel import Document


@pytest.fixture
def w():
    QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(800, 600)
    return win


def test_they_are_objects_reached_from_the_window(w):
    from rcad.model_tools import ModelTools
    from rcad.selection import Selection
    from rcad.sessions import ToolSessions
    for obj, cls in [(w.model_tools, ModelTools), (w.selector, Selection), (w.sessions, ToolSessions)]:
        assert isinstance(obj, cls) and obj.win is w
    names = {c.__name__ for c in type(w).__mro__}
    assert not names & {"ModelToolsMixin", "SelectionMixin", "SessionsMixin"}
    # the window's commands are theirs
    assert type(w).extrude.__name__ == "extrude" and type(w).on_click.__name__ == "on_click"


def test_a_tool_opened_from_the_window_runs_in_the_objects(w):
    from build123d import Box
    from rcad import imports
    from rcad.kernel import Feature
    w.doc = Document([Feature("component", "block", imported={"name": "block", "format": "step", "bodies": 1,
                                                              "brep": imports.pack(Box(10, 10, 10))})])
    w.rebuild()
    w.select_all()
    assert w._selected_bodies() == w.selector._selected_bodies() == [0]
    w.shell()  # the settings bar opens through the sessions object, which holds the window's open session
    assert w._session is not None and w.tool_bar.active
    w._cancel_session()
    assert w._session is None and not w.tool_bar.active and len(w.doc.features) == 1
