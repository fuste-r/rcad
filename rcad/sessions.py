"""The tool settings bar: a tool's values are edited there with the model previewing each change; ✓
keeps it, ✕ puts everything back."""
from __future__ import annotations

import copy

from . import holes, import_edit, merge_scope, patterns
from .kernel import Feature
from .tool_bar import Choice, Number
from .typed_values import evaluate_kept, keepable, names_variable

# step sizes that can keep typed text naming variables, and follow them (see Feature.exprs)
EXPR_KEYS = {"value": "value", "distance": "value", "taper": "taper", "pitch": "pitch", "slide": "value"}


class ToolSessions:
    """The tool settings bar: a tool's values are edited there with the model previewing each change; ✓ keeps it, ✕ puts everything back. The window's `sessions`; it reaches the window through `win`."""

    def __init__(self, win):
        self.win = win

    def _value_session(self, f: Feature, title: str, label: str, new: bool, lo: float, hi: float,
                       nonzero: bool = False):
        """One length on a feature (push/pull distance, fillet radius, chamfer size)."""
        items = [Number("value", label, f.value, lo=lo, hi=hi)]

        def apply(f, v):
            f.value = v["value"]

        def validate(v):
            return f"{label} can't be 0" if nonzero and abs(v["value"]) < 1e-9 else None

        def done(f):
            if f.kind == "fillet":
                f.result_edges = self.win._fillet_result_edges(f)

        self._begin_session(title, items, f, new, apply, done, validate)

    def _shell_session(self, f: Feature, title: str, new: bool):
        """Shell (wall thickness, inside or outside the old outline) or thicken (out adds, in cuts)."""
        if f.kind == "shell":
            sides = [("in", "Inside"), ("out", "Outside")]
            label = "Walls"
        else:
            sides = [("out", "Out (add)"), ("in", "In (cut)")]
            label = "Thickness"
        positive = "in" if f.kind == "shell" else "out"  # the side a positive value means
        negative = "out" if positive == "in" else "in"
        items = [Number("t", label, abs(f.value), lo=1e-4, hi=1e5),
                 Choice("side", "Side", sides, positive if f.value > 0 else negative)]

        def apply(f, v):
            f.value = v["t"] if v["side"] == positive else -v["t"]

        def done(f):
            self.win._last_shell = abs(f.value)

        self._begin_session(title, items, f, new, apply, done)

    def _pattern_session(self, f: Feature, title: str, new: bool):
        """A row or grid (one or two directions: count and spacing each), or copies around an axis
        (count, over a total angle: 360° spreads them evenly round)."""
        p = f.pattern
        steps = self.win.axis_steps(self.win._step_position(f, new))  # construction axes it can run along or about
        along = [(f"ref:{i}", name) for i, name in steps] + [(f"-ref:{i}", f"−{name}") for i, name in steps]
        axes = ([("z", "Z"), ("x", "X"), ("y", "Y")] + ([("picked", "Picked")] if p["axis"] == "picked" else [])
                + [(f"ref:{i}", name) for i, name in steps])

        def shown(value):  # an axis step's choice is "ref:<step>"
            return f"{value}:{f.datum_ref}" if value.lstrip("-") == "ref" else value

        items = [Choice("type", "Pattern", [("linear", "In a row"), ("circular", "Around")], p["type"]),
                 Choice("dir", "Along", patterns.DIRECTIONS + along, shown(p["dir"])),
                 Number("count", "Count", p["count"], quantity="count", lo=2, hi=1000),
                 Number("spacing", "Spacing", p["spacing"], lo=1e-4, hi=1e5),
                 Choice("dir2", "And along", [("none", "—")] + patterns.DIRECTIONS, p["dir2"]),
                 Number("count2", "Count", p["count2"], quantity="count", lo=2, hi=1000),
                 Number("spacing2", "Spacing", p["spacing2"], lo=1e-4, hi=1e5),
                 Choice("axis", "Axis", axes, shown(p["axis"])),
                 Number("count_c", "Count", p["count_c"], quantity="count", lo=2, hi=1000),
                 Number("angle", "Over", p["angle"], quantity="angle", lo=1e-3, hi=360)]

        def apply(f, v):
            p = f.pattern
            for k in ("type", "dir", "dir2", "axis"):
                p[k] = v[k]
            used = v["dir"] if p["type"] == "linear" else v["axis"]
            if used.lstrip("-").startswith("ref:"):  # along / about an axis step
                f.datum_ref = int(used.split(":")[1])
            else:
                f.datum_ref = -1
            for k in ("dir", "axis"):
                p[k] = p[k].split(":")[0]
            for k in ("count", "count2", "count_c"):
                p[k] = int(v[k])
            for k in ("spacing", "spacing2", "angle"):
                p[k] = v[k]
            row, round_ = p["type"] == "linear", p["type"] == "circular"
            for k in ("dir", "count", "spacing", "dir2"):
                self.win.tool_bar.show_item(k, row)
            for k in ("count2", "spacing2"):
                self.win.tool_bar.show_item(k, row and p["dir2"] != "none")
            for k in ("axis", "count_c", "angle"):
                self.win.tool_bar.show_item(k, round_)

        self._begin_session(title, items, f, new, apply)

    def _hole_session(self, f: Feature, title: str, new: bool):
        """A screw hole: size preset, plain / counterbore / countersink, through or to a depth, its
        sizes, and where it is (distances from the face's nearest edges), all previewed live."""
        h = f.hole
        head = "cs_d" if h["type"] == "csink" else "cb_d"
        items = [Choice("size", "Size", [(s, s) for s in holes.ISO], h["size"]),
                 Choice("type", "Type", list(holes.KINDS.items()), h["type"]),
                 Choice("end", "End", [("through", "Through"), ("depth", "Depth")],
                        "through" if h["through"] else "depth"),
                 Number("depth", "Depth", h["depth"], lo=1e-4, hi=1e5),
                 Number("d", "Ø", h["d"], lo=1e-4, hi=1e4),
                 Number("head_d", "Head Ø", h[head], lo=1e-4, hi=1e4),
                 Number("head_depth", "Head depth", h["cb_depth"], lo=1e-4, hi=1e4)]
        for k, r in enumerate(h.get("from") or []):
            items.append(Number(f"from{k}", "From edge" if k == 0 else "and", r["dist"], lo=0, hi=1e5))

        def show(key, value):
            field = self.win.tool_bar.fields.get(key)
            if field is not None:
                field.blockSignals(True)
                field.set_value(value)
                field.blockSignals(False)

        def apply(f, v):
            h = f.hole
            if v["size"] != h["size"]:  # another size: its standard hole and head
                h.update(holes.preset(v["size"]), size=v["size"], type=v["type"])
                show("d", h["d"])
                show("head_d", h["cs_d" if h["type"] == "csink" else "cb_d"])
                show("head_depth", h["cb_depth"])
            elif v["type"] != h["type"]:  # the head field now means the other head
                h["type"] = v["type"]
                show("head_d", h["cs_d" if h["type"] == "csink" else "cb_d"])
            else:
                h["d"], h["cb_depth"] = v["d"], v["head_depth"]
                h["cs_d" if h["type"] == "csink" else "cb_d"] = v["head_d"]
            h["through"], h["depth"] = v["end"] == "through", v["depth"]
            for k, r in enumerate(h.get("from") or []):
                r["dist"] = v[f"from{k}"]
            bar = self.win.tool_bar  # only the settings that apply
            bar.show_item("depth", not h["through"])
            bar.show_item("head_d", h["type"] != "plain")
            bar.show_item("head_depth", h["type"] == "cbore")

        def done(f):
            self.win._last_hole = (f.hole["size"], f.hole["type"])

        self._begin_session(title, items, f, new, apply, done, scoped=True)

    def _import_session(self, f: Feature):
        """An imported part: its scale, small holes and rounds taken away, and for a mesh how simple it
        is made and whether its many-sided holes and pins become round."""
        e = import_edit.settings(f.imported)
        items = [Number("scale", "Scale", e["scale"], "ratio", lo=1e-6, hi=1e6)]
        if import_edit.is_mesh(f.imported):
            items += [Number("simplify", "Simplify within", e["simplify"], lo=0, hi=1e4),
                      Choice("round", "Holes", [("no", "As they are"), ("yes", "Made round")],
                             "yes" if e["round"] else "no")]
        items += [Number("holes", "No holes to Ø", e["holes"], lo=0, hi=1e5),
                  Number("rounds", "No rounds to R", e["rounds"], lo=0, hi=1e5)]
        doc = self.win.doc
        looks = doc.body_looks()
        bodies = len(doc.part.solids()) if doc.part is not None else 0
        faces = len(doc.part.faces()) if doc.part is not None else 0

        def apply(f, v):
            f.imported["edit"] = {**v, "round": v.get("round") == "yes"}
            f.imported["edit"] = import_edit.changed(f.imported)
            if not f.imported["edit"]:
                del f.imported["edit"]

        def done(f):
            part = doc.part
            if part is None:
                return
            if len(part.solids()) == bodies:  # a body scaled away from where it was keeps its look
                now = doc.body_looks()
                for b, look in looks.items():
                    if b not in now:
                        doc.set_look(b, **look)
                self.win.view.update()
            n = len(part.faces())
            self.win.statusBar().showMessage(
                f"The model has {n:,} faces" + (f" (it had {faces:,})." if n != faces else ", as before."), 8000)

        self._begin_session("Edit import", items, f, False, apply, done)

    def _begin_session(self, title, items, f: Feature, new: bool, apply, done=None, validate=None, review=None,
                       scoped=False):
        """Open the settings bar on a feature: new ones are added to the history right away and
        every change rebuilds the model; ✓ keeps it, ✕ puts the history back. One undo step.
        `review()` looks at the rebuilt model: what is wrong with it, or None. `scoped`: with several bodies,
        which of them it joins or cuts can be chosen too."""
        self._settle_session()
        scope = None
        if scoped:
            scope = merge_scope.MergeScope(self.win, f, self.win.doc.part_before(self.win._step_position(f, new)))
            if scope.offered:
                items = [*items, scope.item()]
        self.win._push_undo()
        snapshot = {k: copy.deepcopy(getattr(f, k)) for k in ("value", "cut", "auto", "axis", "offset", "angle",
                                                              "rot_axis", "plane", "copy", "hole", "face", "pattern",
                                                              "datum", "datum_ref", "taper", "keep",
                                                              "new_body", "flip", "through", "op", "ref_sigs", "thread", "exprs",
                                                              "path_ref", "section_refs", "joint", "imported", "sheet")}
        for item in items:  # a size typed with variables shows its formula again
            attr = self._expr_attr(f, item)
            if attr is not None and attr in f.exprs:
                item.text = f.exprs[attr][0]
        if new:
            self.win.doc.add(f)

        def index():
            return next((i for i, x in enumerate(self.win.doc.features) if x is f), None)

        def preview(values):
            if validate is not None:
                err = validate(values)
                if err:
                    return err
            apply(f, values)
            self._keep_exprs(f, items)
            if scope is not None:
                err = scope.use(values)
                if err:
                    return err
            f.version += 1
            self.win.rebuild()
            if scope is not None:
                scope.show()
            return check()

        def check():
            i = index()
            if i is None:
                return "The feature is gone"
            return self.win.doc.errors.get(i) or (review() if review is not None else None)

        def restore():
            if new:
                i = index()
                if i is not None:
                    self.win.doc.delete(i)
            else:
                for k, v in snapshot.items():
                    setattr(f, k, v)
                f.version += 1
            if self.win._undo:
                self.win._undo.pop()  # the snapshot taken when the tool opened
            self.win.rebuild()

        def finished():
            if scope is not None:
                scope.end()
            if done:
                done(f)

        self._open_session(title, items, preview, check, restore, finished)
        if scope is not None and scope.offered and self.win._session is not None:
            self.win._session["pick"] = scope.click

    @staticmethod
    def _expr_attr(f: Feature, item) -> str | None:
        """The step size a settings-bar number sets, or None (it keeps no formula)."""
        if not isinstance(item, Number) or item.quantity not in ("length", "angle"):
            return None
        if item.key == "angle":
            attr = {"revolve": "value", "move": "angle", "joint": "angle", "component": "angle"}.get(f.kind)
        else:
            attr = EXPR_KEYS.get(item.key)
        if attr is None or abs(getattr(f, attr) - item.value) > 1e-9:
            return None  # (shown with another sign, or not that size after all)
        return attr

    def _keep_exprs(self, f: Feature, items):
        """Sizes typed with variables are kept as text so they follow the variables; a size typed
        as a plain number (or changed otherwise) forgets its formula."""
        variables = self.win.doc.variables
        for item in items:
            field = self.win.tool_bar.fields.get(item.key)
            if field is None or not isinstance(item, Number) or item.quantity not in ("length", "angle"):
                continue
            item.value = field.value() if field.value() is not None else item.value
            attr = self._expr_attr(f, item)
            if attr is None:
                continue
            text = field.text()
            if variables and names_variable(text, variables):
                f.exprs[attr] = [keepable(text, self.win.unit, item.quantity), item.quantity]
            else:
                f.exprs.pop(attr, None)
        for attr, (text, quantity) in list(f.exprs.items()):
            try:
                if abs(evaluate_kept(text, variables, quantity) - getattr(f, attr)) > 1e-6:
                    del f.exprs[attr]
            except ValueError:
                del f.exprs[attr]

    def _open_session(self, title, items, preview, check, restore, done=None):
        """preview(values) -> error or None; check() -> error or None; restore() undoes everything."""
        self.win._session = {"preview": preview, "check": check, "restore": restore, "done": done, "error": None}
        self.win.tool_bar.begin(title, items, self._session_changed, self._finish_session, self._cancel_session)
        self._session_changed(self.win.tool_bar.values())

    def _session_changed(self, values: dict | None):
        s = self.win._session
        if s is None or values is None:
            return
        s["error"] = s["preview"](values)
        self.win.tool_bar.set_error(s["error"])

    def _finish_session(self) -> bool:
        """✓ / Enter: keep the result as previewed. Returns False (bar stays open) if it fails."""
        s = self.win._session
        if s is None:
            return True
        err = s["error"] or s["check"]()
        if err:
            self.win.tool_bar.set_error(err)
            return False
        self.win._session = None
        self.win.tool_bar.end()
        if s["done"]:
            s["done"]()
        self.win.view.setFocus()
        return True

    def _cancel_session(self):
        """✕ / Esc: put everything back as it was before the tool opened."""
        s, self.win._session = self.win._session, None
        self.win.tool_bar.end()
        if s is None:
            return
        s["restore"]()
        self.win.view.setFocus()

    def _settle_session(self):
        """Something else is starting: keep the open tool's result, or drop it if it fails."""
        if self.win._session is not None and not self._finish_session():
            self._cancel_session()
