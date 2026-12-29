"""Rebuilds in the worker process, with the window kept responsive, a "Working…" note and a Stop
button. Callers still see rebuild() as a plain call: it returns when the model is ready (True), or
when it was stopped (False: the document is then back as it was after the last finished rebuild)."""
from __future__ import annotations

import os
import time
from collections import OrderedDict

from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from . import errors, script_step
from .kernel import Document
from .worker import RebuildWorker, apply_result

SHOW_BUSY_AFTER = 0.25  # seconds before "Working…" and Stop appear
KEEP_RESULTS = 8  # finished rebuilds kept by document state (so undo, cancel and stop are instant)


class _BusyFilter(QObject):
    """While a rebuild runs: the view can still be turned, panned and zoomed and Stop pressed (or Esc);
    every other click and key waits, so nothing changes the document mid-rebuild."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._drag = None  # (last position, button) of a camera drag in the view

    KEYS = (QEvent.KeyPress, QEvent.KeyRelease, QEvent.ShortcutOverride)
    MOUSE = (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.MouseMove,
             QEvent.Wheel, QEvent.ContextMenu)

    def eventFilter(self, obj, event):
        t = event.type()
        win = self.win
        if t in self.KEYS:
            if t == QEvent.KeyPress and event.key() == Qt.Key_Escape:
                win.stop_rebuild()
            return True
        if t not in self.MOUSE:
            return False
        if obj is win._stop_button:
            return False
        if obj is win.view:
            if getattr(win.view, "_gimbal_drag", None) is not None:  # a gimbal drag: let it end, skip moves
                return t != QEvent.MouseButtonRelease
            return self._camera(event, t)
        return t != QEvent.MouseMove  # hovering elsewhere is harmless; clicks wait

    def _camera(self, event, t) -> bool:
        view = self.win.view
        if t == QEvent.Wheel:
            if not event.modifiers() & Qt.ControlModifier:
                view.camera.zoom(event.angleDelta().y() / 120)
                view.update()
            return True
        if t == QEvent.MouseButtonPress:
            self._drag = (event.position(), event.button())
        elif t == QEvent.MouseButtonRelease:
            self._drag = None
        elif t == QEvent.MouseMove and self._drag is not None:
            last, button = self._drag
            d = event.position() - last
            self._drag = (event.position(), button)
            if button == Qt.MiddleButton or event.modifiers() & Qt.ShiftModifier:
                view.camera.pan(d.x(), d.y(), view.height())
            else:
                view.camera.orbit(-d.x() * 0.4, -d.y() * 0.4)
            view.update()
        return True


class RebuildMixin:
    """Mixed into MainWindow."""

    # tests run rebuilds in-process (RCAD_INLINE_REBUILD=1); the worker path has its own tests
    background_rebuilds = os.environ.get("RCAD_INLINE_REBUILD") != "1"

    def _init_rebuilding(self):
        self._worker = RebuildWorker()
        self._results: OrderedDict = OrderedDict()  # document state -> worker result
        self._last_good = None  # (document dict, result) of the last finished rebuild
        self._shown = None  # the result on show (step keys, to fetch step shapes)
        self._step_cache: dict = {}
        self._busy = False
        self._stop_requested = False
        self._busy_filter = _BusyFilter(self)
        self._busy_label = QLabel("Working…")
        self._stop_button = QPushButton("Stop")
        self._stop_button.setToolTip("Stop the rebuild and undo the change that started it (Esc)")
        self._stop_button.clicked.connect(self.stop_rebuild)
        self.statusBar().addPermanentWidget(self._busy_label)
        self.statusBar().addPermanentWidget(self._stop_button)
        self._busy_label.hide()
        self._stop_button.hide()
        if self.background_rebuilds:
            QTimer.singleShot(0, self._worker.start)  # warm up (importing the kernel takes a moment)

    def stop_rebuild(self):
        if self._busy:
            self._stop_requested = True

    def _run_rebuild(self) -> bool:
        """Rebuild the document. False if it was stopped (and the document put back)."""
        if not self.background_rebuilds:
            self.doc.rebuild()
            return True
        if self._busy:  # never two at once (input is held while one runs)
            return False
        d = self.doc.to_dict()
        codes = {f.script.get("code", "") for f in self.doc.features if f.kind == "script" and f.script}
        if codes:  # (the scripts agreed to run go with it: the worker runs no other)
            d["trusted_scripts"] = sorted(script_step.key(c) for c in codes if script_step.is_trusted(c))
        key = _state(d)
        result = self._results.get(key)
        if result is None:
            result = self._wait_for_worker(d)
            if result is None:
                self._put_back()
                return False
        self._show_result(result)
        return True

    def _wait_for_worker(self, d: dict):
        """Send the document to the worker and keep the window going until it answers. None if stopped."""
        self._worker.submit(d)
        loop = QEventLoop()
        answer = {}
        start = time.monotonic()

        def poll():
            if self._stop_requested:
                loop.quit()
                return
            got = self._worker.poll()
            if got is not None:
                answer["got"] = got
                loop.quit()
            elif time.monotonic() - start > SHOW_BUSY_AFTER and not self._busy_label.isVisible():
                self._busy_label.show()
                self._stop_button.show()

        timer = QTimer()
        timer.timeout.connect(poll)
        timer.start(10)
        self._busy, self._stop_requested = True, False
        QApplication.instance().installEventFilter(self._busy_filter)
        try:
            poll()
            if "got" not in answer and not self._stop_requested:
                loop.exec()
        finally:
            timer.stop()
            QApplication.instance().removeEventFilter(self._busy_filter)
            self._busy = False
            self._busy_label.hide()
            self._stop_button.hide()
        if self._stop_requested or "got" not in answer:
            self._stop_requested = False
            self._worker.stop()  # the only way to interrupt OpenCascade
            return None
        status, data = answer["got"]
        if status == "ok":
            return data
        # the worker failed (or died): do this rebuild here instead
        errors.rebuild_failed(data)
        self._worker.stop()
        self.statusBar().showMessage(f"Background rebuild failed ({data}); rebuilt here instead.", 8000)
        self.doc.rebuild(0)
        return self._inline_result()

    def _inline_result(self):
        """A result made from an in-process rebuild of self.doc (worker fallback)."""
        from .kernel import mesh_arrays
        from .worker import shape_bytes
        doc = self.doc
        n = doc.applied
        return {"posts": [f.to_dict() for f in doc.features[:n]],
                "extras": [{"resolved_cut": f.resolved_cut} for f in doc.features[:n]],
                "errors": dict(doc.errors), "keys": [None] * n, "changed": [False] * n, "inline": True,
                "part": shape_bytes(doc.part), "mesh": mesh_arrays(doc.part) if doc.part is not None else None}

    def _show_result(self, result: dict):
        apply_result(self.doc, result)
        self.doc.shape_source = None if result.get("inline") else self._step_shapes  # inline: its own cache
        self._shown, self._step_cache = result, {}
        d = self.doc.to_dict()  # now with what the steps found: the same state, as it will be sent next
        self._remember(_state(d), result)
        self._last_good = (d, result)

    def _settled(self):
        """The app has finished with a rebuild (e.g. noted each fillet's new edges on its step): this
        state, too, is the one the shown result belongs to (undo snapshots are taken of it)."""
        if self.background_rebuilds and self._shown is not None:
            d = self.doc.to_dict()
            self._remember(_state(d), self._shown)
            self._last_good = (d, self._shown)

    def _remember(self, key: str, result: dict):
        self._results[key] = result
        self._results.move_to_end(key)
        while len(self._results) > KEEP_RESULTS:
            self._results.popitem(last=False)

    def _step_shapes(self, i: int) -> tuple:
        """(before, after) step i, fetched from the worker (for outlining a step)."""
        r = self._shown
        if r is None or i >= len(r["keys"]) or not r["changed"][i] or r["keys"][i] is None:
            return None, None
        want = [r["keys"][i - 1] if i > 0 else None, r["keys"][i]]
        missing = [k for k in want if k is not None and k not in self._step_cache]
        if missing:
            for k, s in zip(missing, self._worker.shapes(missing)):
                self._step_cache[k] = s
        before, after = (self._step_cache.get(k) if k is not None else None for k in want)
        return before, after

    def _put_back(self):
        """After Stop: the document as it was after the last finished rebuild."""
        if self._session is not None:  # the tool that started it closes without another rebuild
            self._session = None
            self.tool_bar.end()
        if getattr(self, "_fillet_live_idx", None) is not None:
            self._fillet_live_idx = None
            self._fillet_preview_r = None
            self._fillet_is_mod = False
        if self._last_good is None:
            d, result = Document().to_dict(), None
        else:
            d, result = self._last_good
        if self._undo and self._undo[-1] == d:
            self._undo.pop()  # the change was undone: its undo step goes too
        self.doc = Document.from_dict(d, rebuild=False)
        if result is not None:
            apply_result(self.doc, result)
            self.doc.shape_source = None if result.get("inline") else self._step_shapes
        self._shown, self._step_cache = result, {}
        if self.mode != "model":
            self.sketch_index = -1
            self.set_mode("model")
        self.mark_dirty()
        self.refresh()
        self.statusBar().showMessage("Stopped: the change that started the rebuild was undone.", 8000)


def _state(d: dict) -> str:
    from .worker import _key
    return _key(d)
