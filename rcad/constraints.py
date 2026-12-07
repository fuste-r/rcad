"""Sketch constraints: adding them (refusing ones that clash), dimensions edited on the sketch,
constraint marks, and mirroring.

An object of its own (MainWindow.constraint_editor), like the sketch editor: it reaches the window
(the sketch, the view, the undo history, the settings bar) through `win`, and the window's menus and
keys call its commands."""
from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QTimer
from PySide6.QtWidgets import QMenu

from .sketch import Constraint, CONSTRAINT_KINDS, QUANTITY, line_angle, reflect_point_across_line
from .typed_values import keepable, names_variable
from .tool_bar import Number, Words

# what each constraint is called (in menus, the tools beside the selection and messages)
CONSTRAINT_LABELS = {
    "horizontal": "Horizontal", "vertical": "Vertical", "coincident": "Coincident", "parallel": "Parallel",
    "perpendicular": "Perpendicular", "equal": "Equal", "distance": "Distance", "spacing": "Spacing",
    "diameter": "Diameter", "expression": "Expression", "fixed": "Fixed", "point_on_line": "Point on line",
    "midpoint": "Midpoint", "point_on_circle": "Point on circle", "point_on_arc": "Point on arc",
    "radius": "Radius", "tangent": "Tangent", "concentric": "Concentric", "angle": "Angle",
    "equal_radius": "Equal radius", "equal_radius_ca": "Equal radius", "equal_radius_aa": "Equal radius",
    "radius_gap": "Offset", "touch_circle": "Tangent", "touch_arc": "Tangent",
    "point_on_spline": "Point on spline", "point_on_ellipse": "Point on ellipse",
}


class ConstraintEditor:
    """Constraints on the sketch being edited (see the module's docstring)."""

    def __init__(self, win):
        self.win = win
        self.mirror_axis = None  # (a_idx, b_idx, line_idx) for the symmetry tool
        self.mirroring = False
        self.menu = None  # the last right-click menu of a dimension on the sketch
        self._conflict_token = 0

    # ---- quick buttons beside the selection

    def quick_kinds(self, pts, lines, circles, arcs=(), splines=(), ellipses=()) -> list[str]:
        """Constraints that fit a sketch selection, likeliest first (same rules as add_constraint)."""
        if ellipses:
            if len(ellipses) == 1 and len(pts) == 1 and not (lines or circles or arcs or splines):
                return [] if pts[0] in self.win.sketch.ellipses[ellipses[0]][1:] else ["point_on_ellipse"]
            return []
        if splines:
            if len(splines) == 1 and len(pts) == 1 and not (lines or circles or arcs):
                return [] if pts[0] in self.win.sketch.splines[splines[0]] else ["point_on_spline"]
            return ["tangent"] if len(splines) == 1 and len(lines) == 1 and not (pts or circles or arcs) else []
        if len(arcs) + len(circles) > 2 and not pts and not lines:
            return ["equal_radius"]
        if arcs:
            if len(arcs) == 1 and not pts and not lines and not circles:
                return ["radius"]
            if len(arcs) == 1 and len(lines) == 1 and not pts and not circles:
                return ["tangent"]
            if len(arcs) == 2 and not pts and not lines and not circles:
                return ["tangent", "equal_radius", "concentric"]
            if len(arcs) + len(circles) == 2 and not pts and not lines:
                return ["equal_radius", "concentric"]
            if len(pts) == 1 and len(arcs) == 1 and not lines and not circles:
                return ["point_on_arc"]
            return []
        if len(circles) == 2 and not pts and not lines:
            return ["equal_radius", "concentric"]
        if lines and not pts and not circles:
            if len(lines) == 1:
                return ["distance", "horizontal", "vertical"]
            if len(lines) == 2:
                if _parallel(self.win.sketch, *lines):  # D: the gap between them
                    return ["parallel", "perpendicular", "equal", "spacing"]
                return ["parallel", "perpendicular", "equal", "angle", "spacing"]
        if pts and not lines and not circles:
            if len(pts) == 2:
                return ["coincident", "distance", "horizontal", "vertical", "expression", "fixed"]
            return ["fixed"]
        if len(pts) == 1 and len(lines) == 1 and not circles:
            return ["point_on_line"]
        if len(lines) == 1 and len(circles) == 1 and not pts:
            return ["tangent"]
        if len(circles) == 1 and not pts and not lines:
            return ["diameter"]
        return []

    # ---- constraints
    def add_constraint(self, kind):
        self.win._push_sketch_undo()
        sk = self.win.sketch
        sel = sorted(self.win.view.sketch_sel)
        pts = [i for k, i in sel if k == "p"]
        lines = [i for k, i in sel if k == "l"]
        circles = [i for k, i in sel if k == "c"]
        arcs = [i for k, i in sel if k == "a"]
        splines = [i for k, i in sel if k == "s"]
        ellipses = [i for k, i in sel if k == "e"]
        new: list[Constraint] = []
        value = None
        if ellipses and kind != "symmetry":
            if kind == "point_on_ellipse" and len(ellipses) == 1 and len(pts) == 1 and not (lines or circles or arcs
                                                                                              or splines):
                if pts[0] in sk.ellipses[ellipses[0]][1:]:
                    self.win.statusBar().showMessage("That point is on the ellipse already.", 6000)
                    return
                sk.constraints.append(Constraint("point_on_ellipse", [pts[0], ellipses[0]]))
                sk.version += 1
                self.win.sketcher.solve()
                return
            self.win.statusBar().showMessage("Ellipses take points held on them; their centre and axis ends take "
                                         "the rest.", 6000)
            return
        if splines and not (kind == "symmetry" and self.mirror_axis is not None):
            if kind == "tangent" and len(splines) == 1 and len(lines) == 1 and not (pts or circles or arcs):
                sp = sk.splines[splines[0]]
                if not set(sk.lines[lines[0]]) & {sp[0], sp[-1]}:
                    self.win.statusBar().showMessage("The spline must end where the line ends.", 6000)
                    return
                if sk.spline_closed(splines[0]):
                    self.win.statusBar().showMessage("A closed spline has no end to make tangent.", 6000)
                    return
                sk.constraints.append(Constraint("tangent_spline", [lines[0], splines[0]]))
                sk.version += 1
                self.win.sketcher.solve()
                return
            if kind == "point_on_spline" and len(splines) == 1 and len(pts) == 1 and not (lines or circles or arcs):
                if pts[0] in sk.splines[splines[0]]:
                    self.win.statusBar().showMessage("The spline runs through that point already.", 6000)
                    return
                new = [Constraint("point_on_spline", [pts[0], splines[0]])]
            else:
                self.win.statusBar().showMessage("Splines take a tangent with a line at their end, and points held on "
                                             "them; their own points take the rest.", 6000)
                return
        if arcs and kind not in ("radius", "tangent", "concentric", "point_on_arc", "symmetry", "fixed",
                                 "equal_radius"):
            self.win.statusBar().showMessage(f"'{kind}' does not apply to arcs.", 6000)
            return
        try:
            if kind == "radius":
                if len(arcs) == 1 and not pts and not lines and not circles:
                    cur = sk.arc_geometry(arcs[0])[1]
                    return self.constraint_session("Radius", Constraint("radius", arcs, cur), new=True)
            elif kind == "tangent":
                if len(lines) == 1 and len(arcs) == 1 and not pts and not circles:
                    shared = set(sk.lines[lines[0]]) & set(sk.arcs[arcs[0]][1:])
                    # (sharing an end: smooth there; otherwise the line touches the arc's circle)
                    new = [Constraint("tangent" if shared else "touch_arc", [lines[0], arcs[0]])]
                elif len(lines) == 1 and len(circles) == 1 and not pts and not arcs:
                    new = [Constraint("touch_circle", [lines[0], circles[0]])]
                elif len(arcs) == 2 and not pts and not lines and not circles:
                    if not set(sk.arcs[arcs[0]][1:]) & set(sk.arcs[arcs[1]][1:]):
                        self.win.statusBar().showMessage("The arcs must share an end.", 6000)
                        return
                    new = [Constraint("tangent_arcs", arcs)]
            elif kind == "equal_radius":
                curves = [("c", i) for i in circles] + [("a", i) for i in arcs]
                if len(curves) >= 2 and not pts and not lines:
                    (t0, i0), rest = curves[0], curves[1:]
                    new = [_equal_radius(t0, i0, t, i) for t, i in rest]
            elif kind == "angle":
                if len(lines) == 2 and not pts and not circles:
                    if _parallel(sk, *lines):
                        self.win.statusBar().showMessage("The lines are parallel: there is no angle to set.", 6000)
                        return
                    cur = line_angle(sk, *lines)
                    return self.constraint_session("Angle", Constraint("angle", lines, cur), new=True)
            elif kind == "concentric":
                centres = [sk.circles[i][0] for i in circles] + [sk.arcs[i][0] for i in arcs]
                if len(centres) == 2 and not pts and not lines and centres[0] != centres[1]:
                    new = [Constraint("coincident", centres)]
            elif kind == "point_on_arc":
                if len(pts) == 1 and len(arcs) == 1 and not lines and not circles:
                    new = [Constraint("point_on_arc", [pts[0], arcs[0]])]
            elif kind in ("horizontal", "vertical"):
                if len(lines) == 1 and not pts and not circles:
                    new = [Constraint(kind, lines)]
                elif len(pts) == 2 and not lines and not circles:
                    new = [Constraint("p" + kind, pts)]
            elif kind == "coincident" and len(pts) == 2 and not lines and not circles:
                new = [Constraint(kind, pts)]
            elif kind in ("parallel", "perpendicular", "equal") and len(lines) == 2 and not pts and not circles:
                new = [Constraint(kind, lines)]
            elif kind == "spacing" and len(lines) == 2 and not pts and not circles:
                a = sk.points[sk.lines[lines[0]][0]]
                b = sk.points[sk.lines[lines[1]][0]]
                c = sk.points[sk.lines[lines[1]][1]]
                ax, ay = a
                (x1, y1), (x2, y2) = b, c
                cur = abs((x2 - x1) * (y1 - ay) - (x1 - ax) * (y2 - y1)) / max(math.hypot(x2 - x1, y2 - y1), 1e-12)
                return self.constraint_session(
                    "Spacing", Constraint("spacing", [sk.lines[lines[0]][0], lines[1]], cur), new=True)
            elif kind == "expression" and len(pts) == 2 and not lines and not circles:
                now = math.dist(sk.points[pts[0]], sk.points[pts[1]])
                return self.expression_session(
                    "Expression", Constraint("expression", [pts[0], pts[1]], expression=f"{round(now, 6):g}"), new=True)
            elif kind == "distance":
                ends = pts if len(pts) == 2 and not lines else list(sk.lines[lines[0]]) if len(lines) == 1 and not pts else None
                if ends:
                    cur = math.dist(sk.points[ends[0]], sk.points[ends[1]])
                    return self.constraint_session("Distance", Constraint(kind, ends, cur), new=True)
            elif kind == "diameter" and len(circles) == 1 and not pts and not lines:
                cur = 2 * sk.circles[circles[0]][1]
                return self.constraint_session("Diameter", Constraint(kind, circles, cur), new=True)
            elif kind == "fixed" and pts and not lines and not circles:
                new = [Constraint(kind, [p]) for p in pts]
            elif kind == "point_on_line" and len(pts) == 1 and len(lines) == 1 and not circles:
                new = [Constraint(kind, [pts[0], lines[0]])]
            elif kind == "symmetry":
                # Two-step mirror: set mirror line
                if self.mirror_axis is None:
                    # Expect exactly one line in selection
                    lines = [i for k, i in sel if k == "l"]
                    if len(lines) == 1 and not pts and not circles:
                        line_idx = lines[0]
                        line_pts = sk.lines[line_idx]
                        a_idx, b_idx = line_pts
                        a = sk.points[a_idx]
                        b = sk.points[b_idx]
                        self.mirror_axis = (a_idx, b_idx, line_idx)
                        self.mirroring = True
                        self.win.statusBar().showMessage(
                            "Select points/lines to mirror across this line, then press Symmetry again.",
                            6000,
                        )
                        # Keep the selection (so the user can add more items)
                        return
                    else:
                        self.win.statusBar().showMessage(
                            "To set a mirror axis, select exactly one line first.", 6000
                        )
                        return
                else:
                    # We have a mirror axis; mirror the selected items
                    if not pts and not lines and not circles and not arcs and not splines and not ellipses:
                        self.win.statusBar().showMessage(
                            "Select points, lines, circles, arcs, splines or ellipses to mirror (or press Escape to "
                            "cancel).", 6000
                        )
                        return
                    self.win._push_sketch_undo()
                    sk = self.win.sketch
                    a_idx, b_idx, mirror_line_idx = self.mirror_axis
                    # Exclude the mirror line and its endpoints from the items to mirror
                    lines = [i for i in lines if i != mirror_line_idx]
                    pts = [i for i in pts if i not in (a_idx, b_idx)]
                    circles = [i for i in circles if not (sk.circles[i][0] in (a_idx, b_idx))]
                    a = sk.points[a_idx]
                    b = sk.points[b_idx]
                    new_constraints = []
                    # Fix only the mirror line endpoints so the axis stays in place
                    new_constraints.append(Constraint("fixed", [a_idx]))
                    new_constraints.append(Constraint("fixed", [b_idx]))

                    mirrored_points = {}

                    def mirrored_point(point_idx):
                        if point_idx not in mirrored_points:
                            reflected = reflect_point_across_line(sk.points[point_idx], a, b)
                            mirrored_points[point_idx] = sk.add_point(reflected[0], reflected[1])
                            new_constraints.append(
                                Constraint("symmetry", [point_idx, mirrored_points[point_idx], mirror_line_idx])
                            )
                        return mirrored_points[point_idx]

                    for p in pts:
                        mirrored_point(p)

                    for l_idx in lines:
                        (p1, p2) = sk.lines[l_idx]
                        new_p1_idx = mirrored_point(p1)
                        new_p2_idx = mirrored_point(p2)
                        sk.add_line(new_p1_idx, new_p2_idx)

                    for ci in circles:
                        center_idx, r = sk.circles[ci]
                        new_center_idx = mirrored_point(center_idx)
                        sk.circles.append((new_center_idx, r))

                    for ai in arcs:  # a mirror image runs the other way round: swap its ends
                        c0, s0, e0 = sk.arcs[ai]
                        sk.add_arc(mirrored_point(c0), mirrored_point(e0), mirrored_point(s0))

                    for ei in ellipses:  # (an elliptical arc's mirror image runs the other way: swap its ends)
                        e = [mirrored_point(p) for p in sk.ellipses[ei]]
                        sk.add_ellipse(*(e if len(e) == 3 else e[:3] + [e[4], e[3]]))

                    copies = {}
                    for si in splines:  # a spline through the mirrored points is the mirror image
                        copies[si] = sk.add_spline([mirrored_point(p) for p in sk.splines[si]])
                    for c in list(sk.constraints):  # a mirrored spline leaves a mirrored line the same way
                        if c.kind == "tangent_spline" and c.refs[1] in copies and c.refs[0] in lines:
                            line = sk.lines[c.refs[0]]
                            twin = next((j for j, ab in enumerate(sk.lines)
                                         if set(ab) == {mirrored_points.get(line[0]), mirrored_points.get(line[1])}), None)
                            if twin is not None:
                                new_constraints.append(Constraint("tangent_spline", [twin, copies[c.refs[1]]]))

                    if new_constraints:
                        sk.constraints += new_constraints
                        sk.version += 1
                        self.mirror_axis = None
                        self.mirroring = False
                        self.win.view.sketch_sel.clear()
                        self.win.sketcher.solve()
                        self.win.statusBar().showMessage(
                            f"Mirrored {len(pts) + len(lines) + len(circles) + len(arcs) + len(splines) + len(ellipses)} item(s).",
                            6000
                        )
                    else:
                        self.win.statusBar().showMessage(
                            "No items selected to mirror.", 6000
                        )
                    return
                # Fallback to old behavior (two points + one line)
                new = [Constraint("symmetry", [pts[0], pts[1], lines[0]])]
        except IndexError:
            new = []
        if not new:
            needs = {"concentric": "two circles or arcs", "equal_radius": "two or more circles or arcs",
                     "angle": "two lines"}.get(kind) or CONSTRAINT_KINDS[kind][0]
            self.win.statusBar().showMessage(f"Select the right items for '{kind}' ({needs}).", 6000)
            return
        self.add_strict(new, kind)

    def add_strict(self, new: list[Constraint], kind: str):
        """Add constraints only if the sketch can take them as it is: one that contradicts or repeats
        others is refused with their names (shown red on the sketch), and so is one that would shrink
        a line, circle or arc to nothing."""
        sk = self.win.sketch
        n0, before = len(sk.constraints), sk.collapsed()
        snapshot = [list(p) for p in sk.points], list(sk.circles)
        sk.constraints += new
        sk.variables = self.win.doc.variables
        ok = sk.solve()
        squashed = sk.collapsed() - before if ok else set()
        if ok and not squashed:
            sk.version += 1
            self.win.view.conflicts = set()
            self.win.sketcher.solve()
            return True
        clash = [i for i in sk.failed if i < n0] if not ok else []
        del sk.constraints[n0:]
        sk.points, sk.circles = snapshot
        if not ok and not clash:  # the solver named only the new one: find what it clashes with
            clash = sk.clashing(new)
        sk.solve()
        label = CONSTRAINT_LABELS.get(kind, kind.replace("_", " ").capitalize())
        if squashed:
            names = {"l": "line", "c": "circle", "a": "arc"}
            what = ", ".join(sorted({names[k] for k, _ in squashed}))
            msg = f"{label} refused: it would shrink a {what} to nothing."
        elif clash:
            msg = (f"{label} refused: it contradicts or repeats "
                   + ", ".join(self.name(sk.constraints[i]) for i in clash) + " (shown in red).")
            self.flash_conflicts(clash)
        else:
            msg = f"{label} refused: no shape fits it together with the sketch's other constraints."
        self.win.statusBar().showMessage(msg, 8000)
        self.win.refresh_constraints()
        self.win._update_regions()
        return False

    def edit_constraint(self, item):
        self.edit_dimension(self.win.constraints.row(item))

    def edit_dimension(self, i: int):
        """Change constraint i's value (a click on its label, or a double-click in the list)."""
        if self.win.mode != "sketch" or not 0 <= i < len(self.win.sketch.constraints):
            return
        self.win._settle_session()
        if self.win.pending is not None:
            self.win.set_tool(self.win.tool)  # drop a half-drawn shape
        self.win.constraints.setCurrentRow(i)
        sk = self.win.sketch
        c = sk.constraints[i]
        if c.expression is not None and c.value is None:  # a two-point expression
            self.win._push_sketch_undo()
            self.expression_session("Expression", c, new=False)
            return
        if c.value is None:
            return
        self.win._push_sketch_undo()
        self.constraint_session(CONSTRAINT_LABELS.get(c.kind, c.kind.title()), c, new=False)

    def delete_dimension(self, i: int):
        """Remove constraint i (a dimension or a mark)."""
        if self.win.mode != "sketch" or not 0 <= i < len(self.win.sketch.constraints):
            return
        self.win.view.sel_constraint = None
        self.win.view.conflicts = set()
        self.win._settle_session()
        self.win._push_sketch_undo()
        group = self.win.sketch.constraints[i].group
        if group:  # one of an offset's distances: the offset stops following, all of it together
            self.win.sketch.constraints = [c for c in self.win.sketch.constraints if c.group != group]
        else:
            self.win.sketch.remove_constraint(i)
        self.win.sketch.version += 1
        self.win.view.set_dim_hover(None)
        self.win.sketcher.solve()

    def select_constraint(self, i: int):
        """A click on a constraint mark: select it (again: drop it), so Delete removes it."""
        if self.win.mode != "sketch" or not 0 <= i < len(self.win.sketch.constraints):
            return
        v = self.win.view
        v.sel_constraint = None if v.sel_constraint == i else i
        v.sketch_sel.clear()
        if v.sel_constraint is not None:
            self.win.constraints.setCurrentRow(i)
            c = self.win.sketch.constraints[i]
            self.win.statusBar().showMessage(f"{self.name(c)} selected: Delete removes it.", 4000)
        v._restyle_dims()
        self.win._update_regions()

    def name(self, c: Constraint) -> str:
        name = CONSTRAINT_LABELS.get(c.kind, c.kind.replace("_", " ").capitalize())
        return f"{name} {self.win.unit.fmt(c.value)}" if c.value is not None else name

    def toggle_marks(self, on: bool):
        self.win.view.show_marks = bool(on)
        self.win.view.update()

    def flash_conflicts(self, cids):
        """Show the constraints a refused one clashed with in red for a few seconds."""
        self.win.view.conflicts = set(cids)
        self.win.view._restyle_dims()
        self.win.view.update()
        token = object()
        self._conflict_token = token

        def clear():
            if getattr(self, "_conflict_token", None) is token:
                self.win.view.conflicts = set()
                self.win.view._restyle_dims()
                self.win.view.update()
        QTimer.singleShot(4000, clear)

    def dimension_menu_at(self, i: int, x: float, y: float):
        """Right-click on a dimension's label: change it or delete it."""
        if self.win.mode != "sketch" or not 0 <= i < len(self.win.sketch.constraints):
            return
        c = self.win.sketch.constraints[i]
        menu = QMenu(self.win.view)
        sized = c.value is not None or c.expression is not None
        if sized:
            menu.addAction("✎ Change", lambda: self.edit_dimension(i))
        menu.addAction("🗑 Delete dimension" if sized else "🗑 Delete constraint", lambda: self.delete_dimension(i))
        self.menu = menu
        menu.popup(self.win.view.mapToGlobal(QPoint(int(x), int(y))))

    def delete_constraint(self):
        i = self.win.constraints.currentRow()
        if i >= 0:
            self.win._push_sketch_undo()
            self.win.sketch.remove_constraint(i)
            self.win.sketch.version += 1
            self.win.sketcher.solve()

    def constraint_session(self, title: str, c: Constraint, new: bool):
        """A sketch dimension in the bar: the sketch re-solves as the value changes.
        The caller has pushed the sketch undo snapshot; new constraints are added here."""
        sk, index = self.win.sketch, self.win.sketch_index
        snapshot = sk.to_dict()
        if new:
            sk.constraints.append(c)
        self.win.view.set_dim_active(next((i for i, x in enumerate(sk.constraints) if x is c), None))
        # each value is solved from the sketch as it was when the dimension opened, so typing 100 doesn't
        # pass through the shapes of 1 and 10 on the way (and get stuck in one of them)
        start = [list(p) for p in sk.points], list(sk.circles)

        quantity = QUANTITY.get(c.kind, "length")

        def solve_from_start() -> bool:
            last = [list(p) for p in sk.points], list(sk.circles)
            sk.points, sk.circles = [list(p) for p in start[0]], list(start[1])
            sk.variables = self.win.doc.variables
            if not sk.solve():  # (quietly: a big change may still be reached from the last value)
                sk.points, sk.circles = last
            return self.win.sketcher.solve()

        def preview(values):
            old_value, points = c.value, [list(p) for p in sk.points]
            tangent = _tangent_lines(sk, c)
            before = {li: _direction(sk, li) for li in tangent}
            c.value = values["value"]
            text = self.win.tool_bar.text("value")  # typed with variables: the dimension keeps the text
            c.expression = keepable(text, self.win.unit, quantity) if names_variable(text, self.win.doc.variables) else None
            for other in sk.constraints:  # an offset's distances change together
                if c.group and other.group == c.group and other.value is not None:
                    other.value = c.value
            sk.version += 1
            if not solve_from_start():
                return f"Can't solve the sketch ({sk.status})"
            if any(float(before[li] @ _direction(sk, li)) <= 0 for li in tangent):
                c.value, sk.points = old_value, points  # a line it rounds would turn back on itself
                sk.version += 1
                self.win.sketcher.solve()
                return "Too big for the lines it joins"
            return None

        def restore():
            self.win.view.set_dim_active(None)
            self.win._sketch_restoring = True
            try:
                self.win._restore_sketch(snapshot, index)
            finally:
                self.win._sketch_restoring = False
            stack = self.win._sketch_undo.get(index)
            if stack:
                stack.pop()  # the snapshot taken when the dimension was started
            sk.version += 1
            self.win.sketcher.solve()

        def done():
            self.win.view.set_dim_active(None)

        if quantity == "angle":
            item = Number("value", "Angle", c.value, "angle", lo=0.01, hi=179.99)
        else:
            item = Number("value", "Value", c.value, lo=1e-6, hi=1e6)
        item.text = c.expression
        items = [item]
        self.win._open_session(title, items, preview, lambda: None, restore, done)


    def expression_session(self, title: str, c: Constraint, new: bool):
        """A two-point distance given by an expression (`2*a + 3`, in mm), typed in the bar; the sketch
        re-solves as it changes. The caller has pushed the sketch undo snapshot."""
        sk, index = self.win.sketch, self.win.sketch_index
        snapshot = sk.to_dict()
        if new:
            sk.constraints.append(c)
        first = c.expression

        def preview(values):
            text = values["expr"].strip()
            if not text:
                return "Type an expression (numbers, variables, + − × ÷)"
            c.expression = text
            sk.version += 1
            if not self.win.sketcher.solve():
                return f"Can't solve the sketch with that ({sk.status})"
            return None

        def restore():
            c.expression = first
            self.win._sketch_restoring = True
            try:
                self.win._restore_sketch(snapshot, index)
            finally:
                self.win._sketch_restoring = False
            stack = self.win._sketch_undo.get(index)
            if stack:
                stack.pop()
            sk.version += 1
            self.win.sketcher.solve()

        def done():
            self.win.statusBar().showMessage(f"Expression: {c.expression}", 6000)

        self.win._open_session(title, [Words("expr", "Distance =", c.expression or "", width=200)], preview, lambda: None,
                           restore, done)


def _parallel(sk, l0, l1) -> bool:
    a = line_angle(sk, l0, l1)
    return a < 1e-6 or a > 180 - 1e-6


def _equal_radius(t0, i0, t1, i1) -> Constraint:
    """Equal radius between a circle ("c") or arc ("a") and another; circles come first."""
    if t0 == "a" and t1 == "c":
        (t0, i0), (t1, i1) = (t1, i1), (t0, i0)
    kind = {"cc": "equal_radius", "ca": "equal_radius_ca", "aa": "equal_radius_aa"}[t0 + t1]
    return Constraint(kind, [i0, i1])


def _tangent_lines(sk, c) -> list[int]:
    """For a radius dimension, the lines its arc is tangent to (a sketch fillet's lines)."""
    if c.kind != "radius":
        return []
    return [k.refs[0] for k in sk.constraints if k.kind == "tangent" and k.refs[1] == c.refs[0]]


def _direction(sk, li):
    import numpy as np
    a, b = sk.lines[li]
    return np.asarray(sk.points[b], float) - np.asarray(sk.points[a], float)
