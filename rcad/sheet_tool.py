"""The sheet metal commands (see sheet_metal.py for the part itself):

▭ Sheet metal: the sketch's closed outline as a plate (thickness, inside bend radius, K-factor), a
body of its own when there is a model already.
⊓ Flange: on the selected straight edges of a sheet metal part, flanges bent up or down (length,
angle), added to its step; the bend radius is the part's.
📄 Flat pattern…: the part unfolded, saved as DXF (the outline to cut, the bend lines dashed).

Each is one undo step; double-clicking the step in the history edits the plate's settings."""
from __future__ import annotations

import copy
import os

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from . import sheet_metal
from .kernel import Feature
from .tool_bar import Choice, Number

WAYS = [("up", "Up"), ("down", "Down")]


class SheetTool:
    """The sheet metal commands of one main window (`win.sheet_tool`)."""

    def __init__(self, win):
        self.win = win
        self.last = {"t": 2.0, "r": 2.0, "k": sheet_metal.K_STEEL, "length": 20.0, "angle": 90.0, "up": True}

    # -- the plate
    def start(self) -> bool:
        win = self.win
        win._settle_session()
        i = win.model_tools._sketch_for_extrude()
        if i is None or not win.doc.features[i].sketch.regions():
            QMessageBox.information(win, "Sheet metal", "Draw the plate's outline in a sketch first (one closed shape).")
            return False
        sk = win.doc.features[i].sketch
        chosen = sorted(sk.selected_regions())
        profiles = [list(next(p for p in sk.selection if sk.region_at(*p) == r)) for r in chosen] or None
        sheet = sheet_metal.new_sheet(self.last["t"], self.last["r"])
        sheet["k"] = self.last["k"]
        f = Feature("sheet", "Sheet metal", sketch_ref=i, sheet=sheet, profiles=profiles,
                    new_body=win.doc.part is not None)
        self.session(f, "Sheet metal", new=True)
        return True

    def session(self, f: Feature, title: str, new: bool):
        s = f.sheet
        items = [Number("t", "Thickness", s["t"], lo=1e-3, hi=1e3),
                 Number("r", "Bend radius", s["r"], lo=0.0, hi=1e4),
                 Number("k", "K-factor", s.get("k", sheet_metal.K_STEEL), "ratio", lo=0.0, hi=1.0)]
        if self.win.doc.part is not None or not new:
            items.append(Choice("body", "Makes", [("new", "A body of its own"), ("add", "Added to the model")],
                                "new" if f.new_body else "add"))

        def apply(f, v):
            f.sheet = {**f.sheet, "t": float(v["t"]), "r": float(v["r"]), "k": float(v["k"])}
            if "body" in v:
                f.new_body = v["body"] == "new"

        def done(f):
            self.last.update(t=f.sheet["t"], r=f.sheet["r"], k=f.sheet["k"])

        self.win._begin_session(title, items, f, new, apply, done)

    # -- flanges
    def sheet_step(self) -> int | None:
        """The sheet metal step to work on: the one picked in the history, or else the last."""
        feats = self.win.doc.features
        row = self.win._current_step()
        if row is not None and feats[row].kind == "sheet":
            return row
        steps = [i for i, f in enumerate(feats[:self.win.doc.applied]) if f.kind == "sheet"]
        return steps[-1] if steps else None

    def picked_edges(self) -> list[np.ndarray]:
        """The selected model edges' middles (world)."""
        m = self.win.doc.mesh
        if m is None:
            return []
        out = []
        for k in sorted(self.win.view.sel_edges):
            if 0 <= k < len(m._edge_shapes):
                out.append(np.asarray(tuple(m._edge_shapes[k] @ 0.5), float))
        return out

    def flange(self, mids: list | None = None) -> bool:
        """Flanges on the outline edges under the selected edges (or at `mids`, world points)."""
        win = self.win
        win._settle_session()
        i = self.sheet_step()
        if i is None:
            win.statusBar().showMessage("Make a sheet metal part first (▭ Sheet metal, from a sketch).", 6000)
            return False
        mids = self.picked_edges() if mids is None else [np.asarray(p, float) for p in mids]
        if not mids:
            win.statusBar().showMessage("Select the straight edges of the sheet metal part to put flanges on.", 6000)
            return False
        f = win.doc.features[i]
        try:
            face, sketch = win.doc.sheet_face(f)
        except ValueError as e:
            win.statusBar().showMessage(f"Can't add a flange: {e}", 6000)
            return False
        t, r = float(f.sheet["t"]), float(f.sheet["r"])
        have = [tuple(np.round(sheet_metal.edge_for(face, fl["at"])[0], 6)) for fl in f.sheet.get("flanges", [])]
        new = []
        for p in mids:
            uv = np.asarray(sketch.plane.to_uv(p), float)[:2]
            try:
                a, b, _n = sheet_metal.edge_for(face, uv)
            except ValueError as e:
                win.statusBar().showMessage(f"Can't add a flange: {e}", 6000)
                return False
            # (an edge of the plate itself: on the outline, not out on a flange already there)
            seg, rel = b - a, uv - a
            off = abs(float(seg[0] * rel[1] - seg[1] * rel[0])) / max(float(np.linalg.norm(seg)), 1e-9)
            key = tuple(np.round(a, 6))
            if off > t + 1e-6 or key in have or any(tuple(np.round(q["start"], 6)) == key for q in new):
                continue
            new.append({"at": [round(float(c), 6) for c in (a + b) / 2], "start": a})
        if not new:
            win.statusBar().showMessage("Pick straight edges of the plate's outline that have no flange yet.", 6000)
            return False
        added = [{"at": q["at"]} for q in new]
        keep = copy.deepcopy(f.sheet.get("flanges", []))
        n = len(added)
        items = [Number("length", "Length", self.last["length"], lo=0.0, hi=1e5),
                 Number("angle", "Angle", self.last["angle"], "angle", lo=1.0, hi=180.0),
                 Choice("way", "Bends", WAYS, "up" if self.last["up"] else "down")]

        def apply(f, v):  # (the step's flanges as they were, and these)
            f.sheet = {**f.sheet, "flanges": copy.deepcopy(keep) + [
                {**a, "length": float(v["length"]), "angle": float(v["angle"]), "up": v["way"] == "up"} for a in added]}

        def done(f):
            fl = f.sheet["flanges"][-1]
            self.last.update(length=fl["length"], angle=fl["angle"], up=fl["up"])

        win._begin_session(f"Flange ({n} edge{'s' if n != 1 else ''})", items, f, False, apply, done)
        return True

    # -- the flat pattern
    def save_flat(self, path: str | None = None) -> str | None:
        win = self.win
        win._settle_session()
        i = self.sheet_step()
        if i is None:
            win.statusBar().showMessage("There is no sheet metal part to unfold.", 5000)
            return None
        try:
            flat = win.doc.flat_pattern(i)
        except ValueError as e:
            QMessageBox.warning(win, "Flat pattern", f"Can't unfold it: {e}")
            return None
        if path is None:
            base = os.path.splitext(os.path.basename(win.path))[0] if win.path else "part"
            start = os.path.join(os.path.dirname(win.path or ""), f"{base} flat.dxf")
            path, _ = QFileDialog.getSaveFileName(win, "Flat pattern", start, "DXF (*.dxf)")
            if not path:
                return None
            if not path.lower().endswith(".dxf"):
                path += ".dxf"
        try:
            sheet_metal.write_dxf(path, flat, win.unit.name)
        except OSError as e:
            QMessageBox.warning(win, "Flat pattern", f"Can't write {path}: {e}")
            return None
        w, h = flat["size"]
        win.statusBar().showMessage(f"Wrote {os.path.basename(path)}: a blank {win.unit.fmt(w)} × {win.unit.fmt(h)} "
                                    f"with {len(flat['bends']) // 2} bend{'s' if len(flat['bends']) != 2 else ''}.",
                                    6000)
        return path
