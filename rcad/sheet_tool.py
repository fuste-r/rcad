"""The sheet metal commands (see sheet_metal.py for the part itself):

▭ Sheet metal: the sketch's closed outline as a plate (thickness, inside bend radius, K-factor), a
body of its own when there is a model already.
⊓ Flange: on the selected straight edges of a sheet metal part, flanges bent up or down (length,
angle), added to its step; the bend radius is the part's; In from one end / and the other: on part
of the edge (a bend relief cut beside an end it stops short of); Side tabs: flanges off its side
edges (to close a box's corners, say). Then, on a flange's far edge: another
flange, a hem folded back (the gap between its layers) or a jog stepping it over (its offset). An edge
with a flange already (or one of the flange's own edges) changes that flange.
📄 Flat pattern…: the part unfolded, saved as DXF (the outline to cut, the bend lines dashed).

Each is one undo step; double-clicking the step in the history edits the plate's settings (and its
corner reliefs: where two flanges meet, a square or round cut, both flanges stopping short of it)."""
from __future__ import annotations

import copy
import os

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from . import sheet_metal, picks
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
            win.picks.say("Sheet metal", "Draw the plate's outline in a sketch first: one closed shape.", "Sketch",
                          win.shortcut_sketch)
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
        relief = s.get("relief") or {}
        items = [Number("t", "Thickness", s["t"], lo=1e-3, hi=1e3),
                 Number("r", "Bend radius", s["r"], lo=0.0, hi=1e4),
                 Number("k", "K-factor", s.get("k", sheet_metal.K_STEEL), "ratio", lo=0.0, hi=1.0),
                 Choice("relief", "Corner relief", sheet_metal.RELIEFS, relief.get("shape", "none")),
                 Number("relief_size", "Its size (0: the bend's)", float(relief.get("size", 0.0)), lo=0.0, hi=1e4),
                 Choice("bend_relief", "Bend relief", sheet_metal.BEND_RELIEFS,
                        (s.get("bend_relief") or {}).get("shape", "square")),
                 Number("bend_relief_size", "Its width (0: the thickness)",
                        float((s.get("bend_relief") or {}).get("size", 0.0)), lo=0.0, hi=1e4)]
        if self.win.doc.part is not None or not new:
            items.append(Choice("body", "Makes", [("new", "A body of its own"), ("add", "Added to the model")],
                                "new" if f.new_body else "add"))

        def apply(f, v):
            f.sheet = {**f.sheet, "t": float(v["t"]), "r": float(v["r"]), "k": float(v["k"])}
            if v["relief"] != "none" or f.sheet.get("relief"):
                f.sheet["relief"] = {"shape": v["relief"], "size": float(v["relief_size"])}
            self.win.tool_bar.show_item("relief_size", v["relief"] != "none")
            if v["bend_relief"] != "square" or v["bend_relief_size"] or f.sheet.get("bend_relief"):
                f.sheet["bend_relief"] = {"shape": v["bend_relief"], "size": float(v["bend_relief_size"])}
            self.win.tool_bar.show_item("bend_relief_size", v["bend_relief"] != "none")
            if "body" in v:
                f.new_body = v["body"] == "new"

        def done(f):
            self.last.update(t=f.sheet["t"], r=f.sheet["r"], k=f.sheet["k"])

        self.win._begin_session(title, items, f, new, apply, done)
        self.win.tool_bar.show_item("relief_size", relief.get("shape", "none") != "none")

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

    THEN = [("none", "Nothing"), ("flange", "A flange"), ("hem", "A hem"), ("jog", "A jog")]
    THEN_WAYS = [("same", "The same way"), ("back", "The other way")]
    TABS = [("none", "None"), ("start", "At one end"), ("end", "At the other"), ("both", "At both ends")]
    TAB_WAYS = [("in", "Inward"), ("out", "Outward")]

    @staticmethod
    def _tabs_now(fl: dict) -> str:
        ends = {tab.get("end") for tab in fl.get("tabs", [])}
        return "both" if ends == {"start", "end"} else ends.pop() if ends else "none"

    def flange(self, mids: list | None = None) -> bool:
        """Flanges on the outline edges under the selected edges (or at `mids`, world points); an edge
        that has a flange already (or one of that flange's edges) changes that flange instead."""
        win = self.win
        win._settle_session()
        i = self.sheet_step()
        if i is None:
            win.picks.say("Flange", "Flanges go on a sheet metal part: make one from a sketch first.", "Sheet metal", win.sheet_metal)
            return False
        mids = self.picked_edges() if mids is None else [np.asarray(p, float) for p in mids]
        if not mids:
            win.picks.ask("Flange", "Click the straight edges to bend flanges on", picks.EDGES, self.flange)
            return False
        f = win.doc.features[i]
        try:
            face, sketch = win.doc.sheet_face(f)
        except ValueError as e:
            win.statusBar().showMessage(f"Can't add a flange: {e}", 6000)
            return False
        flanges = f.sheet.get("flanges", [])
        have = {tuple(np.round(sheet_metal.edge_for(face, fl["at"])[0], 6)): k for k, fl in enumerate(flanges)}
        reach = self._reach(f.sheet)
        targets: list = []  # the flanges' numbers (changed) or {"at": …} (new)
        for p in mids:
            uv = np.asarray(sketch.plane.to_uv(p), float)[:2]
            try:
                a, b, _n = sheet_metal.edge_for(face, uv)
            except ValueError as e:
                win.statusBar().showMessage(f"Can't add a flange: {e}", 6000)
                return False
            seg, rel = b - a, uv - a
            off = abs(float(seg[0] * rel[1] - seg[1] * rel[0])) / max(float(np.linalg.norm(seg)), 1e-9)
            key = tuple(np.round(a, 6))
            if key in have:  # (an edge of a flange there already: that flange)
                if off <= reach.get(have[key], 0.0) + 1e-6 and have[key] not in targets:
                    targets.append(have[key])
                continue
            if off > float(f.sheet["t"]) + 1e-6 or any(isinstance(q, dict) and q["key"] == key for q in targets):
                continue  # (not on the plate's outline)
            targets.append({"at": [round(float(c), 6) for c in (a + b) / 2], "key": key})
        if not targets:
            win.statusBar().showMessage("Pick straight edges of the plate's outline (or of a flange).", 6000)
            return False
        keep = copy.deepcopy(flanges)
        first = keep[targets[0]] if isinstance(targets[0], int) else None
        start = first if first is not None else {"length": self.last["length"], "angle": self.last["angle"],
                                                 "up": self.last["up"]}
        more = (start.get("more") or [{}])[0]
        tab0 = (start.get("tabs") or [{}])[0]
        n = len(targets)
        items = [Number("length", "Length", float(start.get("length", 0.0)), lo=0.0, hi=1e5),
                 Number("angle", "Angle", float(start.get("angle", 90.0)), "angle", lo=1.0, hi=180.0),
                 Choice("way", "Bends", WAYS, "up" if start.get("up", True) else "down"),
                 Choice("then", "Then", self.THEN, more.get("kind", "none") if start.get("more") else "none"),
                 Choice("then_way", "Bent", self.THEN_WAYS, more.get("way", "same")),
                 Number("then_length", "Its length", float(more.get("length", 10.0)), lo=0.0, hi=1e5),
                 Number("then_angle", "Its angle", float(more.get("angle", 90.0)), "angle", lo=1.0, hi=180.0),
                 Number("gap", "Gap", float(more.get("gap", f.sheet["t"])), lo=1e-3, hi=1e3),
                 Number("offset", "Offset", float(more.get("offset", 3 * f.sheet["t"])), lo=0.0, hi=1e4),
                 Number("from", "In from one end", float(start.get("from", 0.0)), lo=0.0, hi=1e5),
                 Number("to", "and the other", float(start.get("to", 0.0)), lo=0.0, hi=1e5),
                 Choice("tabs", "Side tabs", self.TABS, self._tabs_now(start)),
                 Number("tab_length", "Tab length", float(tab0.get("length", 10.0)), lo=0.0, hi=1e5),
                 Number("tab_angle", "Tab angle", float(tab0.get("angle", 90.0)), "angle", lo=1.0, hi=180.0),
                 Choice("tab_way", "Tabs bend", self.TAB_WAYS, "in" if tab0.get("inward", True) else "out")]

        def apply(f, v):  # (the step's other flanges as they were; these with the values)
            then = v["then"]
            extra = []
            if then != "none":
                m = {"kind": then, "way": v["then_way"], "length": float(v["then_length"])}
                if then in ("flange", "jog"):
                    m["angle"] = float(v["then_angle"])
                if then == "hem":
                    m["gap"] = float(v["gap"])
                if then == "jog":
                    m["offset"] = float(v["offset"])
                extra = [m]
            mine = {"length": float(v["length"]), "angle": float(v["angle"]), "up": v["way"] == "up",
                    "from": float(v["from"]), "to": float(v["to"])}
            tabs = [{"end": end, "length": float(v["tab_length"]), "angle": float(v["tab_angle"]),
                     "inward": v["tab_way"] == "in"} for end in {"start": ["start"], "end": ["end"],
                                                             "both": ["start", "end"]}.get(v["tabs"], [])]
            mine["tabs"] = tabs
            out = copy.deepcopy(keep)
            for tg in targets:
                if isinstance(tg, int):
                    out[tg] = {**out[tg], **mine, "more": extra + list(out[tg].get("more", []))[1:]}
                else:
                    out.append({"at": tg["at"], **mine, "more": extra})
                fl = out[tg] if isinstance(tg, int) else out[-1]
                for key in ("more", "tabs"):  # (kept out of the file when there are none)
                    if not fl[key]:
                        del fl[key]
                for key in ("from", "to"):
                    if not fl[key]:
                        del fl[key]
            f.sheet = {**f.sheet, "flanges": out}
            bar = self.win.tool_bar
            bar.show_item("then_way", then != "none")
            bar.show_item("then_length", then != "none")
            bar.show_item("then_angle", then in ("flange", "jog"))
            bar.show_item("gap", then == "hem")
            bar.show_item("offset", then == "jog")
            for key in ("tab_length", "tab_angle", "tab_way"):
                bar.show_item(key, v["tabs"] != "none")

        def done(f):
            fl = f.sheet["flanges"][targets[0] if isinstance(targets[0], int) else -1]
            self.last.update(length=fl["length"], angle=fl["angle"], up=fl["up"])

        what = "Flange" if all(isinstance(tg, dict) for tg in targets) else "Change flange"
        win._begin_session(f"{what} ({n} edge{'s' if n != 1 else ''})", items, f, False, apply, done)
        then = items[3].current
        tabs = self._tabs_now(start) != "none"
        for key, shown in (("then_way", then != "none"), ("then_length", then != "none"),
                           ("then_angle", then in ("flange", "jog")), ("gap", then == "hem"), ("offset", then == "jog"),
                           ("tab_length", tabs), ("tab_angle", tabs), ("tab_way", tabs)):
            win.tool_bar.show_item(key, shown)
        return True

    @staticmethod
    def _reach(sheet: dict) -> dict[int, float]:
        """How far out from its edge (in the plate's plane) each flange reaches, roughly: its edges
        picked lie within this of the outline edge it is on."""
        t, r = float(sheet["t"]), float(sheet["r"])
        out = {}
        for k, fl in enumerate(sheet.get("flanges", [])):
            parts, _b = sheet_metal.section_path(fl, r, t)
            far = 0.0
            for part in parts:
                if part[0] == "line":
                    pts = [part[1], part[2]]
                else:
                    c, m0, a = part[1], part[2], part[3]
                    pts = [c + sheet_metal._rot(m0 - c, a * x) for x in np.linspace(0, 1, 9)]
                far = max(far, max(abs(float(q[0])) for q in pts))
            out[k] = far + t + r
        return out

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
