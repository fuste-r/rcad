import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.app import MainWindow
from rcad.kernel import Feature
from rcad.sketch import Sketch, standard_plane
from rcad.worker import Builder, apply_result

from test_history import BLOCK, PEG, history


# -- the worker's cache (in this process)

def test_the_cache_reuses_every_step_whose_content_and_history_are_unchanged():
    b = Builder()
    doc = history(fillet_radius=2.0)
    apply_result(doc, b.rebuild(doc.to_dict()))
    assert b.applied == 5 and doc.errors == {} and doc.features[2].ref_sigs  # the fillet found its edge
    b.rebuild(doc.to_dict())
    assert b.applied == 0  # sent back as it came: nothing to do
    doc.features[4].value = 7
    b.rebuild(doc.to_dict())
    assert b.applied == 1  # only the step that changed
    doc.features[4].value = 5
    r = b.rebuild(doc.to_dict())
    assert b.applied == 0  # back as before: still cached
    apply_result(doc, r)
    same = history(fillet_radius=2.0)
    same.rebuild(0)
    assert doc.part.volume == pytest.approx(same.part.volume)


def test_a_failed_step_comes_back_as_an_error():
    b = Builder()
    doc = history()  # the fillet is too big
    r = b.rebuild(doc.to_dict())
    apply_result(doc, r)
    assert list(doc.errors) == [2] and "too large" in doc.errors[2]
    assert doc.part.volume == pytest.approx(BLOCK + PEG) and len(doc.mesh.faces) == 12


# -- the app, rebuilding in the worker process

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow()
    w.background_rebuilds = True
    w.doc = history(fillet_radius=2.0)
    yield w
    w._worker.close()


def test_rebuilds_in_the_worker_match_and_steps_can_be_outlined(win):
    assert win.rebuild()
    doc = win.doc
    assert doc.errors == {} and doc.part.volume < BLOCK + PEG and len(doc.mesh.faces) == 13
    assert win.features.item(2).text().startswith("2: Fillet")
    faces, edges = doc.step_outline(2)  # shapes fetched from the worker
    assert len(faces) == 1 and len(edges) == 4
    assert len(doc.step_outline(4)[0]) == 6


def test_undo_is_answered_from_the_results_already_made(win, monkeypatch):
    win.rebuild()
    win._push_undo()
    win.doc.features[4].value = 8
    win.doc.features[4].version += 1
    assert win.rebuild()
    tall = win.doc.part.volume
    monkeypatch.setattr(win._worker, "submit", lambda d: pytest.fail("the worker was asked again"))
    win.undo()
    assert win.doc.part.volume == pytest.approx(tall - 10 * 10 * 3)


def _slow(win, seconds=5.0):
    win._worker.delay = seconds


def test_stop_undoes_the_change_and_its_undo_step(win):
    win.rebuild()
    n, undo = len(win.doc.features), len(win._undo)
    seen = {}

    def press_stop():
        seen["busy"] = not win._busy_label.isHidden() and not win._stop_button.isHidden()
        win._stop_button.click()
    _slow(win)
    QTimer.singleShot(600, press_stop)
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 40, 10, 50)
    assert win.commit(Feature("sketch", "S3", sketch=sk)) is False
    assert seen["busy"]  # "Working…" and Stop were showing
    assert len(win.doc.features) == n and len(win._undo) == undo
    assert win.statusBar().currentMessage().startswith("Stopped")
    assert win._busy_label.isHidden() and win.doc.part is not None
    win._worker.delay = 0
    assert win.rebuild() and win.doc.errors == {}  # a new worker takes over


def test_escape_stops_it_and_other_keys_wait(win):
    win.rebuild()
    win._push_undo()
    before = win.doc.features[4].value
    win.doc.features[4].value = 9
    win.doc.features[4].version += 1
    _slow(win)
    pressed = []

    def keys():
        QTest.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)  # undo: held back
        pressed.append(win.doc.features[4].value)
        QTest.keyClick(win.view, Qt.Key_Escape)
    QTimer.singleShot(400, keys)
    assert win.rebuild() is False
    assert pressed == [9] and win.doc.features[4].value == before


def test_the_session_that_started_it_closes_on_stop(win):
    win.rebuild()
    win.features.setCurrentRow(4)
    win.edit_feature(win.features.item(4))
    assert win.tool_bar.active
    _slow(win)
    QTimer.singleShot(400, win.stop_rebuild)
    win.tool_bar.fields["distance"].setText("12")
    assert not win.tool_bar.active and win._session is None
    assert win.doc.features[4].value == 5


def test_if_the_worker_fails_it_is_rebuilt_here(win, monkeypatch):
    monkeypatch.setattr(win._worker, "submit", lambda d: None)
    monkeypatch.setattr(win._worker, "poll", lambda: ("fail", "boom"))
    assert win.rebuild()
    assert win.doc.errors == {} and win.doc.part.volume < BLOCK + PEG
    assert len(win.doc.step_outline(2)[0]) == 1  # outlines come from the in-process rebuild


def test_a_shapes_request_never_takes_a_rebuilds_answer():
    """Outlining a step (shapes) while a rebuild is under way waits for nothing and takes nothing: the
    rebuild's answer stays for it, and a late answer to shapes is passed over (each says what it answers)."""
    import time
    from rcad.worker import RebuildWorker
    worker = RebuildWorker()
    try:
        worker.delay = 0.5
        worker.submit(history(fillet_radius=2.0).to_dict())
        assert worker.rebuilding and worker.shapes(["a", "b"]) == [None, None]  # (at once, not sent)
        got, end = None, time.monotonic() + 60
        while got is None and time.monotonic() < end:
            got = worker.poll()
            time.sleep(0.02)
        status, result = got
        assert status == "ok" and isinstance(result, dict) and "posts" in result and not worker.rebuilding
        worker._conn.send(("shapes", ["no such key"]))  # an answer nobody waits for any more...
        time.sleep(0.5)
        worker.delay = 0.0
        worker.submit(history(fillet_radius=3.0).to_dict())
        got, end = None, time.monotonic() + 60
        while got is None and time.monotonic() < end:
            got = worker.poll()
            time.sleep(0.02)
        assert got[0] == "ok" and isinstance(got[1], dict)  # ...is skipped: the rebuild's own comes back
    finally:
        worker.close()
