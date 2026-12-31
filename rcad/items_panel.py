"""The Items panel: what the model is made of, by kind (bodies, sketches, the reference planes and
construction planes and axes, and the history's folders with what is in them), each with a check box that shows or hides it
in the view. Hiding never changes the model: a hidden body is still there (and exported), a hidden
plane still places what uses it. Switching a step off is the History panel's check box.

The Top, Front and Right planes aren't part of the project: showing them is no change to it, or undo step.

Clicking a body or reference plane selects it; double-clicking a sketch edits it; clicking a plane, axis or folder
step picks its row in the History panel."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

from . import datum, step_rows

ROLE = Qt.UserRole  # ("body", index) | ("step", index) | ("ref", plane name) | ("folder", id) | ("group", name)
GROUPS = [("bodies", "Bodies"), ("sketches", "Sketches"), ("datums", "Planes and axes"), ("folders", "Folders")]


class ItemsPanelMixin:
    """Mixed into MainWindow."""

    def _init_items_panel(self) -> QTreeWidget:
        t = QTreeWidget()
        t.setItemDelegate(step_rows.CheckDelegate(t))
        t.setHeaderHidden(True)
        t.setColumnCount(1)
        t.itemChanged.connect(self._item_toggled)
        t.itemClicked.connect(self._item_clicked)
        t.itemDoubleClicked.connect(self._item_opened)
        self.items_tree = t
        self._items_filling = False
        self._items_handling = False  # inside the tree's own signal: rebuild it once that returns
        self._items_later = False
        self._items_open = {key: True for key, _ in GROUPS}  # which groups are unfolded
        t.itemExpanded.connect(lambda it: self._remember_open(it, True))
        t.itemCollapsed.connect(lambda it: self._remember_open(it, False))
        return t

    def _remember_open(self, item, on: bool):
        what = item.data(0, ROLE)
        if what and what[0] == "group":
            self._items_open[what[1]] = on

    # -- filling it
    def item_rows(self) -> dict[str, list[tuple]]:
        """What the panel lists, by group: (label, what, shown, greyed, children)."""
        doc = self.doc
        out = {key: [] for key, _ in GROUPS}
        solids = doc.part.solids() if doc.part is not None else []
        looks = doc.body_looks()
        isolated = self._isolated_bodies() if hasattr(self, "_isolated_bodies") else None
        for b, s in enumerate(solids):
            bb = s.bounding_box()
            size = " × ".join(f"{round(v, 2):g}" for v in (bb.size.X, bb.size.Y, bb.size.Z))
            shown = not looks.get(b, {}).get("hidden") and (isolated is None or b in isolated)
            name = looks.get(b, {}).get("name") or f"Body {b + 1}"
            out["bodies"].append((f"{name}  ({size} mm)", ("body", b), shown, False, []))
        out["datums"] = [(f"{name} ({plane[0]})", ("ref", name), name in self.view.shown_planes(), False, [])
                         for name, plane in datum.PLANES.items()]
        applied = doc.applied
        for i, f in enumerate(doc.features):
            label = f.name or f.kind.title()
            if f.kind == "sketch":
                out["sketches"].append((label, ("step", i), f.visible, i >= applied, []))
            elif f.kind in ("plane", "axis"):
                off = "" if f.visible else "  (switched off)"
                sketching = self.view.sketch is not None  # (these aren't drawn in one)
                out["datums"].append((label + off + ("  (not shown in a sketch)" if sketching else ""), ("step", i),
                                      not f.hidden, sketching or i >= applied or not f.visible, []))
        for fid, info in doc.folders.items():
            kids = [(f"{i}: {doc.features[i].name or doc.features[i].label(self.unit)}", ("step", i),
                     self._step_shown(i), i >= applied, []) for i in doc.folder_steps(fid)]
            out["folders"].append((info.get("name") or "Folder", ("folder", fid), None, False, kids))
        return out

    def _step_shown(self, i: int) -> bool | None:
        """Whether step i is shown in the view (None: it has nothing to show or hide there)."""
        f = self.doc.features[i]
        if f.kind == "sketch":
            return f.visible
        if f.kind in ("plane", "axis"):
            return not f.hidden
        return None

    def refresh_items(self):
        if self._items_handling:  # (clearing the tree under the item whose signal is running would crash)
            if not self._items_later:
                self._items_later = True
                QTimer.singleShot(0, self._refresh_items_later)
            return
        t = self.items_tree
        self._items_filling = True
        t.blockSignals(True)
        try:
            t.clear()
            every = self.item_rows()
            for key, title in GROUPS:
                rows = every[key]
                group = QTreeWidgetItem([f"{title} ({len(rows)})"])
                group.setData(0, ROLE, ("group", key))
                group.setFlags(group.flags() & ~Qt.ItemIsSelectable)
                font = group.font(0)
                font.setBold(True)
                group.setFont(0, font)
                t.addTopLevelItem(group)
                states = []
                for label, what, shown, greyed, kids in rows:
                    item = self._item(group, label, what, shown, greyed)
                    for k_label, k_what, k_shown, k_greyed, _ in kids:
                        self._item(item, k_label, k_what, k_shown, k_greyed)
                    if what[0] == "folder":
                        shown = _together([k[2] for k in kids])
                        if shown is not None:
                            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                            item.setCheckState(0, shown)
                        item.setExpanded(True)
                    states.append(shown if isinstance(shown, Qt.CheckState) or shown is None
                                  else (Qt.Checked if shown else Qt.Unchecked))
                together = _together(states)
                if together is not None and key != "folders":
                    group.setFlags(group.flags() | Qt.ItemIsUserCheckable)
                    group.setCheckState(0, together)
                group.setExpanded(self._items_open.get(key, True))
        finally:
            t.blockSignals(False)
            self._items_filling = False

    def _refresh_items_later(self):
        self._items_later = False
        self.refresh_items()

    def _item(self, parent, label, what, shown, greyed) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [label])
        item.setData(0, ROLE, what)
        if shown is not None and what[0] != "folder":
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if shown else Qt.Unchecked)
            item.setToolTip(0, "Show or hide it in the view (the model doesn't change)")
        if greyed:
            item.setForeground(0, QColor(140, 140, 140))
        return item

    # -- showing and hiding
    def _item_toggled(self, item, _column=0):
        if self._items_filling:
            return
        what = item.data(0, ROLE)
        on = item.checkState(0) != Qt.Unchecked
        if what[0] == "group":
            targets = _children(item)
        elif what[0] == "folder":
            targets = [("step", i) for i in self.doc.folder_steps(what[1]) if self._step_shown(i) is not None]
        else:
            targets = [what]
        self._items_handling = True
        try:
            self.show_items(targets, on)
        finally:
            self._items_handling = False

    def show_items(self, targets: list[tuple], on: bool):
        """Show (or hide) bodies ("body", k), sketch, plane and axis steps ("step", i) and reference planes
        ("ref", name) in the view. One undo step (none for reference planes); the model doesn't change."""
        planes = [k for kind, k in targets if kind == "ref"]
        for name in planes:
            self.view.show_plane(name, on)
        if planes:
            self._update_regions()  # (one that was selected isn't now)
        bodies = [k for kind, k in targets if kind == "body"]
        steps = [i for kind, i in targets if kind == "step" and self._step_shown(i) not in (None, on)]
        if self.doc.part is not None:
            looks = self.doc.body_looks()
            bodies = [b for b in bodies if bool(looks.get(b, {}).get("hidden")) == on]
        else:
            bodies = []
        if not bodies and not steps:
            self.refresh_items()
            return
        self._push_undo()
        for b in bodies:
            self.doc.set_look(b, hidden=not on)
        for i in steps:
            f = self.doc.features[i]
            if f.kind == "sketch":
                f.visible = on
            else:
                f.hidden = not on
        if on and self.isolated is not None and bodies:
            self.isolated = None  # showing a body ends isolating
        self.mark_dirty()
        self.view.overlay_sketches = self._shown_sketches()
        self._sync_construction()
        self.refresh_looks()  # (and this panel)
        self._update_regions()
        self.refresh()
        self.view.update()

    # -- picking
    def _item_clicked(self, item, _column=0):
        what = item.data(0, ROLE)
        if what is None or self.mode != "model":
            return
        if what[0] == "body":
            self.select_bodies([what[1]])
        elif what[0] == "ref":
            if what[1] in self.view.planes_on:
                self.cancel()  # (whatever else is selected)
                self.view.sel_plane = what[1]
                self._update_regions()
                self.view.update()
        elif what[0] == "step":
            self.features.setCurrentRow(self._row_of(what[1]))

    def _item_opened(self, item, _column=0):
        what = item.data(0, ROLE)
        if what and what[0] == "step":
            self.edit_feature(self.features.item(self._row_of(what[1])))

    def select_bodies(self, bodies: list[int]):
        """Select whole bodies in the view (as double-clicking one does)."""
        m = self.doc.mesh
        if m is None:
            return
        keep = set(bodies) - self.view.hidden_bodies
        self.view.sel_faces = {f for f in range(len(m.faces)) if m.face_body[f] in keep}
        self.view.sel_edges = set()
        self._update_regions()
        if hasattr(self, "_refresh_quick"):
            self._refresh_quick()
        if hasattr(self, "_refresh_tag"):
            self._refresh_tag()
        self.view.update()


def _together(states: list):
    """One check state for several (None: nothing to check)."""
    states = [s if isinstance(s, Qt.CheckState) else (Qt.Checked if s else Qt.Unchecked)
              for s in states if s is not None]
    if not states:
        return None
    if all(s == Qt.Checked for s in states):
        return Qt.Checked
    if all(s == Qt.Unchecked for s in states):
        return Qt.Unchecked
    return Qt.PartiallyChecked


def _children(item):
    out = []
    for k in range(item.childCount()):
        c = item.child(k)
        what = c.data(0, ROLE)
        if what and what[0] in ("body", "step", "ref"):
            out.append(what)
    return out
