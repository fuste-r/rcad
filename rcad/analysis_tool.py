"""Inspect → Draft / Overhang / Wall thickness / Clearance: the faces coloured by their angle to a
direction, or by how thick their wall is or how wide the gap they face (see analysis.py), while the
settings bar is open, with a key in the corner of the view and
how many faces need work. The direction and angle are set in the bar and remembered for next time;
✓ or ✕ puts the model's own colours back. Nothing in the project changes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

from . import analysis
from .tool_bar import Choice, Number

DEFAULTS = {"draft": ("+z", 1.0), "overhang": ("+z", 45.0), "thickness": ("", 1.0), "clearance": ("", 0.5)}
MEASURED = ("thickness", "clearance")


class AnalysisTool:
    """The draft and overhang colouring of one main window (`win.analysis_tool`)."""

    def __init__(self, win):
        self.win = win
        self.kind: str | None = None  # shown now ("draft" / "overhang"), or None
        self.settings = dict(DEFAULTS)  # {kind: (direction, angle)} as last used
        self.classes = None  # each triangle's class, while shown
        self.report: dict = {}
        self.key: QLabel | None = None
        self._style = None  # the display style to go back to
        self._measured = None  # (mesh, kind, reach, distances): thickness or clearance kept for a smaller limit

    def start(self, kind: str) -> bool:
        win = self.win
        win._settle_session()
        mesh = win.view.mesh
        if mesh is None or not len(mesh.tris):
            win.statusBar().showMessage("Make a body first: the analysis colours the model's faces.", 4000)
            return False
        getattr(win, "tutorial_note", lambda _n: None)(kind)
        self.kind = kind
        way, angle = self.settings[kind]
        if kind == "draft":
            items = [Choice("dir", "Pull", analysis.DIRECTIONS, way),
                     Number("angle", "Draft", angle, "angle", lo=0.0, hi=45.0)]
        elif kind == "overhang":
            items = [Choice("dir", "Up", analysis.DIRECTIONS, way),
                     Number("angle", "Steepest", angle, "angle", lo=0.0, hi=89.0)]
        else:
            items = [Number("angle", "Thinnest wall" if kind == "thickness" else "Narrowest gap", angle,
                            "length", lo=0.01, hi=1000.0)]
        view = win.view
        if view.style in ("hidden_lines", "wireframe"):  # (they don't show the faces' colours)
            self._style = view.style
            win.set_display("shaded_edges", save=False)
        win._open_session(f"{analysis.KINDS[kind]} analysis", items, self._preview, lambda: None,
                          self._finish, self._finish)
        return True

    def _preview(self, values: dict):
        win, kind = self.win, self.kind
        way, angle = values.get("dir", ""), float(values["angle"])
        if angle <= 0:
            return "Give a size above 0"
        self.settings[kind] = (way, angle)
        mesh = win.view.mesh
        if mesh is None or not len(mesh.tris):
            return "There is no model to colour"
        least = None
        if kind in MEASURED:
            d = self.distances(mesh, kind, angle)
            self.classes = analysis.classify_distance(kind, d, angle)
            finite = d[np.isfinite(d)]
            least = float(finite.min()) if len(finite) else None
        else:
            self.classes = analysis.classify(kind, mesh.verts, mesh.tris, analysis.direction(way), angle)
        self.report = analysis.face_report(self.classes, mesh.tri_face, analysis.tri_areas(mesh.verts, mesh.tris),
                                           kind)
        self.report["least"] = least
        win.view.analysis = analysis.colours(self.classes)
        win.view.update()
        self._show_key()
        win.statusBar().showMessage(analysis.summary(kind, self.report), 0)
        return None

    def distances(self, mesh, kind: str, limit: float) -> np.ndarray:
        """Each triangle's wall thickness or gap, measured once as far as needed (a smaller limit
        afterwards uses the same; a larger one measures again)."""
        reach = max(2.0 * limit, limit + 1.0)
        kept = self._measured
        if kept is not None and kept[0] is mesh and kept[1] == kind and kept[2] >= reach:
            return kept[3]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            d = analysis.ray_distances(mesh.verts, mesh.tris, kind == "clearance", reach)
        finally:
            QApplication.restoreOverrideCursor()
        self._measured = (mesh, kind, reach, d)
        return d

    def _show_key(self):
        view = self.win.view
        if self.key is None:
            self.key = QLabel(view)
            self.key.setStyleSheet("QLabel { background: rgba(255,255,255,215); color: #222; border-radius: 4px;"
                                   " padding: 5px 8px; }")
        rows = []
        faces, area = self.report.get("faces", {}), self.report.get("area", {})
        whole = sum(area.values()) or 1.0
        for k, word in analysis.WORDS[self.kind]:
            r, g, b = (int(c * 255) for c in analysis.COLOURS[k])
            rows.append(f"<span style='color: rgb({r},{g},{b})'>■</span> {word}: {faces.get(k, 0)} "
                        f"<span style='color:#666'>({100 * area.get(k, 0) / whole:.0f}% of the area)</span>")
        way, angle = self.settings[self.kind]
        unit = self.win.unit
        if self.kind == "draft":
            head = f"Draft {angle:g}° pulled {dict(analysis.DIRECTIONS)[way]}"
        elif self.kind == "overhang":
            head = f"Overhang over {angle:g}° printed {dict(analysis.DIRECTIONS)[way]} up"
        else:
            least = self.report.get("least")
            head = (f"Walls thinner than {unit.fmt(angle)}" if self.kind == "thickness"
                    else f"Gaps narrower than {unit.fmt(angle)}")
            if least is not None:
                rows_tail = (f"<span style='color:#666'>{'Thinnest' if self.kind == 'thickness' else 'Narrowest'}: "
                             f"{unit.fmt(least)}</span>")
                rows.append(rows_tail)
        self.key.setText(f"<b>{head}</b><br>" + "<br>".join(rows))
        self.key.adjustSize()
        self.key.move(12, 12)  # (top left: the settings bar and tool line are along the bottom)
        self.key.show()

    def _finish(self):
        win = self.win
        self.kind, self.classes, self._measured = None, None, None
        win.view.analysis = None
        if self.key is not None:
            self.key.hide()
        if self._style is not None:
            win.set_display(self._style, save=False)
            self._style = None
        win.view.update()
        win.statusBar().clearMessage()
