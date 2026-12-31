"""Project files: new, open, save (crash-safe), export, autosave and recovery."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from . import drawing_import, dxf, import_edit, imports, script_step
from .kernel import Document, Feature
from .recent import note_project
from .tool_bar import Choice, Number

SOLID_GLOBS = " ".join(f"*{ext}" for ext in imports.FORMATS)
SOLIDS = f"Parts: STEP, IGES, BREP, STL, 3MF ({SOLID_GLOBS})"
MANY_FACES = 1000  # an imported mesh of more is slow to work on: simplifying it is offered

FILE_FILTER = "rCad project (*.rcad)"


def simplify_within(shape) -> float:
    """How far off a simplified mesh may be without it showing: about a thousandth of its size, a round number."""
    size = float(shape.bounding_box().diagonal) * 1e-3
    return next((v for v in (0.5, 0.2, 0.1, 0.05, 0.02) if v <= size * 1.2), 0.01)


class FilesMixin:
    """Project files: new, open, save (crash-safe), export, autosave and recovery. Mixed into MainWindow."""

    # ---- files
    AUTOSAVE_MS = 60_000  # how often unsaved changes are copied for recovery after a crash

    def autosave(self) -> bool:
        """Copy unsaved changes to the recovery folder (never to the project file itself)."""
        if not self.dirty:
            return False
        try:
            self.autosaver.write(self.doc, self.path)
            return True
        except Exception as e:  # a full disk or a document that won't serialise: keep working
            self.statusBar().showMessage(f"Autosave failed: {e}", 8000)
            return False

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Discard unsaved changes?")
        return r == QMessageBox.Yes

    def _load(self, doc, path):
        self._cancel_session()
        self.autosaver.clear()  # the document it copied is being replaced
        self.doc, self.path = doc, path
        self.console.forget_trust()  # (its macros are asked about before they first run)
        script_step.forget()  # (and its script steps, before they are built)
        self.script_tool.ask_trust(doc)
        self.console._fill_macros()
        self.sketch_index = -1
        self._starter_sketch = None
        self._undo.clear()
        self._redo.clear()
        self._clear_sketch_history()
        self.set_mode("model")
        self._run_rebuild()
        self.mark_dirty(False)
        self._apply_units()
        self.variants_tool.refresh()
        self.view.frame_all()
        self._refresh_fillet_result_edges()

    def file_new(self):
        if self._confirm_discard():
            from .settings_dialog import new_units
            self._load(Document(units=new_units()), None)
            self.start_fresh()

    def file_open(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", FILE_FILTER)
        if path:
            self._open_path(path)

    def open_project(self, path: str) -> bool:
        """Open the project at path (File → Open recent), asking first about unsaved changes."""
        return self._confirm_discard() and self._open_path(path)

    def _open_path(self, path: str) -> bool:
        try:
            self._load(Document.load(path, rebuild=False), path)
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(self, "Open failed", str(e))
            return False
        note_project(path)
        return True

    def file_save(self):
        if self.path is None:
            return self.file_save_as()
        try:
            self.doc.save(self.path)
            self.mark_dirty(False)
            self.autosaver.clear()
            note_project(self.path)
        except OSError as e:
            QMessageBox.warning(self, "Save failed", str(e))

    def file_save_as(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save project", self.path or "model.rcad", FILE_FILTER)
        if path:
            self.path = path if path.endswith(".rcad") else path + ".rcad"
            self.file_save()

    def file_export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export", "model.step", "STEP (*.step *.stp);;STL (*.stl);;3MF, bodies in their colours (*.3mf)")
        if path:
            try:
                self.doc.export(path)
                getattr(self, "tutorial_note", lambda _n: None)("export")
            except Exception as e:  # kernel or I/O error
                QMessageBox.warning(self, "Export failed", str(e))

    def export_sketch_dxf(self, i: int | None, path: str | None = None) -> bool:
        """Write sketch step i as DXF (asking where, unless path is given)."""
        if i is None or not 0 <= i < len(self.doc.features) or self.doc.features[i].kind != "sketch":
            return False
        f = self.doc.features[i]
        if path is None:
            name = "".join(ch for ch in (f.name or "sketch") if ch.isalnum() or ch in " -_").strip() or "sketch"
            path, _ = QFileDialog.getSaveFileName(self, "Export sketch", f"{name}.dxf", "DXF (*.dxf)")
            if not path:
                return False
            if not path.lower().endswith(".dxf"):
                path += ".dxf"
        try:
            n = dxf.write(f.sketch, path)
        except Exception as e:  # I/O error
            QMessageBox.warning(self, "Export failed", str(e))
            return False
        parts = [f"{v} {k if v != 1 else k[:-1]}" for k, v in n.items() if v]
        self.statusBar().showMessage(f"Exported {f.name or 'the sketch'} as DXF: {', '.join(parts) or 'empty'}.", 6000)
        return True

    def file_import(self):
        drawings = "Drawings (*.dxf *.svg)"
        path, _ = QFileDialog.getOpenFileName(
            self, "Import", "", f"{drawings};;{SOLIDS}" if self.mode == "sketch"
            else f"Parts and drawings ({SOLID_GLOBS} *.dxf *.svg);;{SOLIDS};;{drawings}")
        if path:
            self.import_file(path)

    def import_file(self, path: str) -> bool:
        """Add the solid bodies of a STEP, IGES or BREP file, or an STL or 3MF mesh made solid, as an import
        step (at the rollback marker); a DXF or SVG
        drawing goes into the open sketch (or a new one)."""
        if os.path.splitext(path)[1].lower() in drawing_import.FORMATS:
            return self.import_drawing(path)
        try:
            data = imports.read(path)
        except ValueError as e:
            QMessageBox.warning(self, "Import failed", str(e))
            return False
        notes = imports.take_notes(data)
        name = os.path.splitext(data["name"])[0]
        if not self.commit(Feature("import", name, imported=data)):
            return False
        self._look_as_read(data, notes.get("parts", []))
        self.refresh()
        self.view.frame_all()
        n = data["bodies"]
        said = [f"Imported {data['name']}: {n} bod{'y' if n == 1 else 'ies'}."]
        if "simplified" in notes:
            said.append(f"It had too many triangles: simplified within {self.unit.fmt(notes['simplified'])}.")
        if "left_out" in notes:
            k = notes["left_out"]
            said.append(f"{k} object{'s' if k != 1 else ''} left out: the mesh isn't closed.")
        faces = len(imports.unpack(data["brep"]).faces()) if import_edit.is_mesh(data) else 0
        if faces > MANY_FACES:
            step = self.doc.features[self.doc.applied - 1]
            within = simplify_within(imports.unpack(data["brep"]))
            self.picks.say(data["name"], f"It has {faces:,} faces, which makes every change slower.",
                           f"Simplify within {self.unit.fmt(within)}", lambda: self._simplify_import(step, within), stay=True)
        self.statusBar().showMessage(" ".join(said), 6000 if len(said) == 1 else 12000)
        return True

    def _simplify_import(self, step, within: float):
        """Open an imported mesh's settings with it simplified, to look at and keep (✓) or not."""
        if any(f is step for f in self.doc.features):
            self._import_session(step)
            self.tool_bar.set_values({"simplify": within})

    def _look_as_read(self, data: dict, parts: list[dict]) -> None:
        """Give the bodies just imported the names and colours they have in their file (not a body that
        joined one that was there already)."""
        if not parts or self.doc.part is None:
            return
        now = [(np.asarray(tuple(s.center())), float(s.volume)) for s in self.doc.part.solids()]
        for solid, part in zip(imports.unpack(data["brep"]).solids(), parts):
            c, v = np.asarray(tuple(solid.center())), float(solid.volume)
            b = next((k for k, (d, w) in enumerate(now) if np.linalg.norm(c - d) < 1e-4 and abs(v - w) <= 1e-6 * v), None)
            if b is not None and (part["name"] or part["color"]):
                self.doc.set_look(b, name=part["name"], color=part["color"], alpha=max(part["alpha"], 0.1))

    def import_drawing(self, path: str | None = None) -> bool:
        """Bring a DXF or SVG drawing into the open sketch (outside a sketch: a new one on the chosen
        plane), previewed in the settings bar with its scale and a move."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import drawing", "", "Drawings (*.dxf *.svg)")
            if not path:
                return False
        try:
            d = drawing_import.read(path)
        except ValueError as e:
            QMessageBox.warning(self, "Import failed", str(e))
            return False
        if self.mode != "sketch":
            self.new_sketch()
            if self.mode != "sketch":
                return False
            self.doc.features[self.sketch_index].name = os.path.splitext(d.name)[0]
        sk, put_back, restore = self._sketch_session_start()
        x0, y0, x1, y1 = d.bounds()
        svg = path.lower().endswith(".svg")  # a page's corner means nothing: centre it
        added = set()

        def preview(values):
            put_back()
            k = values["scale"]
            du, dv = values["dx"], values["dy"]
            if values["place"] == "centre":
                du, dv = du - k * (x0 + x1) / 2, dv - k * (y0 + y1) / 2
            try:
                added.clear()
                added.update(drawing_import.place(sk, d, k, du, dv))
            except ValueError as e:
                return f"Can't place it: {e}"
            if not self.sketcher.solve():
                return f"Can't solve the sketch ({sk.status})"
            self.view.sketch_sel = set(added)
            return None

        def done():
            self.view.sketch_sel = set()
            self.refresh()  # the sketch's row says how constrained it is now
            self.view.frame_all()
            n = len(added)
            extra = f"; {d.approximated} curve{'s' if d.approximated != 1 else ''} as short lines" \
                if d.approximated else ""
            self.statusBar().showMessage(f"Imported {d.name}: {n} piece{'s' if n != 1 else ''}{extra}.", 8000)

        places = [("file", "As in the file"), ("centre", "Centred on the origin")]
        bar = [Choice("place", "Place", places, "centre" if svg else "file"),
               Number("scale", "Scale", 1.0, "ratio", lo=1e-6, hi=1e6),
               Number("dx", "ΔX", 0.0), Number("dy", "ΔY", 0.0)]
        self._open_session(f"Import {d.name}", bar, preview, lambda: None, restore, done)
        return True

    def closeEvent(self, e):
        if not self._confirm_discard():
            e.ignore()
            return
        self.stop_rebuild()
        self.autosave_timer.stop()
        self.autosaver.clear()  # closed on purpose: nothing to recover
        self._worker.close()
        e.accept()
