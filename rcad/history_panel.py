"""The History panel: one row per step, folder rows over the steps grouped under them, and
the rollback bar after the applied steps. Steps are dragged to reorder them, F2 renames, Ctrl+G
groups the selected steps into a folder that folds (double-click its row), and the bar is dragged
up to roll back.

Each step's row holds its index (Qt.UserRole); the bar's and a folder's hold None, and a folder's
also holds its id (FOLDER)."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QListWidgetItem, QMenu

from . import icons, sketch_face, step_rows

FOLDER = Qt.UserRole + 1
ICON = Qt.UserRole + 2  # the row's icon (redrawn when the theme changes)
INDENT = "    "
FOLLOW_FACE, LEAVE_FACE = "Move with the face it is on", "Stay where it is"  # of a sketch, see sketch_face


def _kept(seq: list[int]) -> set[int]:
    """The longest run of `seq` already in order: the steps a drag left where they were."""
    best = [[x] for x in seq]
    for k, x in enumerate(seq):
        for m in range(k):
            if seq[m] < x and len(best[m]) + 1 > len(best[k]):
                best[k] = best[m] + [x]
    return set(max(best, key=len)) if seq else set()


class HistoryPanelMixin:
    # ---- rows
    def _step_of(self, item) -> int | None:
        return None if item is None else item.data(Qt.UserRole)

    def _folder_of(self, item) -> str | None:
        return None if item is None else item.data(FOLDER)

    def _current_step(self) -> int | None:
        return self._step_of(self.features.currentItem())

    def _layout(self) -> list[tuple]:
        """The panel's rows: ("step", i), ("folder", id) before a folder's first step, and ("marker",)."""
        rows, applied, fs = [], self.doc.applied, self.doc.features
        for i, f in enumerate(fs):
            if i == applied:
                rows.append(("marker",))
            if f.folder and (i == 0 or fs[i - 1].folder != f.folder):
                rows.append(("folder", f.folder))
            rows.append(("step", i))
        if applied == len(fs):
            rows.append(("marker",))
        return rows

    def _row_of(self, i: int) -> int:
        return self._layout().index(("step", i))

    def _folder_row(self, fid: str) -> int:
        return self._layout().index(("folder", fid))

    def _shown_sketches(self):
        """The sketches drawn over the model: switched on, and above the rollback bar."""
        return [f.sketch for f in self.doc.features[:self.doc.applied] if f.kind == "sketch" and f.visible]

    def refresh(self):
        tool = getattr(self, "variants_tool", None)
        if tool is not None:  # (the Variant list follows undo, redo and opening a project)
            tool.refresh()
        mats = getattr(self, "materials_tool", None)
        if mats is not None and mats.dialog is not None and mats.dialog.isVisible():
            mats.refresh()
        row = self.features.currentRow()
        self.features.blockSignals(True)
        self.features.clear()
        for entry in self._layout():
            if entry[0] == "marker":
                self.features.addItem(self._marker_item())
            elif entry[0] == "folder":
                self.features.addItem(self._folder_item(entry[1]))
            else:
                item = self._step_item(entry[1])
                self.features.addItem(item)
                f = self.doc.features[entry[1]]
                item.setHidden(bool(f.folder) and not self.doc.folders[f.folder]["open"])
        self.features.blockSignals(False)
        if 0 <= row < self.features.count():
            self.features.setCurrentRow(row)
        self.show_step_info()
        self.view.overlay_sketches = self._shown_sketches()
        self._sync_construction()
        self.view.set_mesh(self.exploded_mesh(self.exploded) if getattr(self, "exploded", 0.0) else self.doc.mesh)
        self.refresh_looks()
        self.refresh_constraints()
        self.hover_region = None  # the geometry under the cursor may have changed
        self._update_regions()

    def refresh_history_icons(self):
        """Draw the rows' icons again (in a new theme's colours)."""
        for r in range(self.features.count()):
            item = self.features.item(r)
            if item.data(ICON):
                item.setIcon(icons.icon(item.data(ICON)))
        self.show_step_info()

    def show_step_info(self):
        """The picked step's details under the list: its name and kind, its settings, what it is built
        from, and whether it failed, is switched off or rolled back."""
        label = getattr(self, "step_info", None)
        if label is None:
            return
        i = self._current_step()
        if i is None or not 0 <= i < len(self.doc.features):
            label.setText("<span style='color:gray'>Pick a step to see it here; double-click it to change it.</span>")
            return
        from html import escape
        f = self.doc.features[i]
        title = escape(f.name or f.kind.replace("_", " ").title())
        lines = [f"<b>{title}</b> <span style='color:gray'>· step {i + 1}</span>", escape(step_rows.details(self.doc, i, self.unit))]
        if not f.name and lines[1].startswith(title):  # (not its kind twice)
            lines[1] = lines[1][len(title):].removeprefix(step_rows.SEP)
        lines = [t for t in lines if t]
        built = [k for k in self.doc.uses(i) if k != i]
        if built:
            names = ", ".join(escape(step_rows.called(self.doc, k)) for k in built)
            lines.append(f"<span style='color:gray'>Built from</span> {names}")
        if i in self.doc.errors:
            lines.append(f"<span style='color:#d9534f'>⚠ {escape(self.doc.errors[i])}</span>")
        elif i >= self.doc.applied:
            lines.append("<span style='color:gray'>Rolled back: not applied</span>")
        elif not f.visible and f.kind != "sketch":
            lines.append("<span style='color:gray'>Switched off</span>")
        lines.append("<span style='color:gray'>Double-click to change it · F2 renames it</span>")
        label.setText("<br>".join(lines))

    def _step_item(self, i: int) -> QListWidgetItem:
        f, applied = self.doc.features[i], self.doc.applied
        text = step_rows.title(self.doc, i, self.unit)
        failed = self.doc.errors.get(i)
        off = not f.visible and f.kind != "sketch"  # switched off (a sketch only hides its curves)
        if failed:
            text = f"⚠ {text}  — {failed}"
        elif off:
            text = f"{text}  (off)"
        item = QListWidgetItem(INDENT + text if f.folder else text)
        item.setData(Qt.UserRole, i)
        key = "warning" if failed else icons.BY_KIND.get(f.kind, "step_other")
        item.setData(ICON, key)
        item.setIcon(icons.icon(key))
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if f.visible else Qt.Unchecked)
        if i >= applied:
            item.setForeground(QColor(140, 140, 140))
            font = item.font()
            font.setItalic(True)
            item.setFont(font)
            item.setToolTip("Rolled back: not applied. Drag the rollback bar below it (or right-click "
                            "→ Roll to end) to apply it.")
        elif failed:
            item.setForeground(QColor(220, 60, 60))
            item.setToolTip(f"This step failed and is skipped: {failed}\n"
                            "Double-click to edit it, or uncheck it to switch it off.")
        elif off:
            item.setForeground(QColor(140, 140, 140))
            item.setToolTip("Switched off: the model is built without this step, and steps built "
                            "from it fail. Check it to switch it back on.")
        elif f.kind == "sketch":
            item.setToolTip("Unchecked, the sketch's curves are hidden. Hover to see what was made "
                            "from it.")
        else:
            item.setToolTip("Hover to see what this step made (highlighted) and what it is built "
                            "from (green). Uncheck it to switch it off.")
        return item

    def _folder_item(self, fid: str) -> QListWidgetItem:
        folder, steps = self.doc.folders[fid], self.doc.folder_steps(fid)
        failed = sum(1 for k in steps if k in self.doc.errors)
        text = f"{'▾' if folder['open'] else '▸'} 📁 {folder['name']} ({len(steps)})"
        if failed:
            text = f"⚠ {text}  — {failed} failed"
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, None)
        item.setData(FOLDER, fid)
        item.setData(ICON, "folder")
        item.setIcon(icons.icon("folder"))
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled | Qt.ItemIsUserCheckable)
        on = sum(1 for k in steps if self.doc.features[k].visible)
        item.setCheckState(Qt.Checked if on == len(steps) else Qt.Unchecked if not on else Qt.PartiallyChecked)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        if failed:
            item.setForeground(QColor(220, 60, 60))
        elif steps and steps[0] >= self.doc.applied:
            item.setForeground(QColor(140, 140, 140))
        item.setToolTip("A folder of steps. Double-click to fold or unfold it, F2 to rename it, "
                        "uncheck it to switch all its steps off; drag it to move its steps together.")
        return item

    def _marker_item(self) -> QListWidgetItem:
        n = self.doc.applied
        item = QListWidgetItem("▲ New steps go here ▲" if n == len(self.doc.features)
                               else f"▲ Rolled back to here · {len(self.doc.features) - n} below not applied")
        item.setData(Qt.UserRole, None)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
        item.setForeground(QColor(70, 130, 220))
        item.setTextAlignment(Qt.AlignCenter)
        item.setToolTip("Drag this bar up to see the model as it was at that step; new steps are added "
                        "here. Right-click a step → Roll to end to apply everything again.")
        return item

    def _step_menu(self, pos):
        item = self.features.itemAt(pos)
        if item is None:
            return
        if item not in self.features.selectedItems():
            self.features.setCurrentItem(item)
        menu = QMenu(self.features)
        fid = self._folder_of(item)
        i = self._step_of(item)
        marker = i is None and fid is None
        f = self.doc.features[i] if i is not None else None
        for a in self.step_actions:
            t = a.text()
            if fid is not None:
                if t in ("Rename", "Move up", "Move down", "Ungroup", "Delete"):
                    menu.addAction(a)
                if t == "Rename":
                    fold = menu.addAction("Unfold" if not self.doc.folders[fid]["open"] else "Fold")
                    fold.triggered.connect(lambda _=False, fid=fid: self.toggle_folder(fid))
                continue
            if t == "Sketch on this plane" and not (f and f.kind == "plane"):
                continue
            if t == "Export as DXF…" and not (f and f.kind == "sketch"):
                continue
            if t == FOLLOW_FACE and not (f and f.kind == "sketch" and f.datum_ref < 0 and not f.ref_sigs):
                continue
            if t == LEAVE_FACE and not (f and f.kind == "sketch" and f.ref_sigs):
                continue
            if t == "Ungroup" and not (f and f.folder):
                continue
            if not marker or t == "Roll to end":
                menu.addAction(a)
        menu.exec(self.features.viewport().mapToGlobal(pos))

    def follow_face(self, i: int | None):
        """Sketch step i goes, from now on, where the face it lies on goes."""
        if i is None or self.mode != "model" or self.doc.features[i].kind != "sketch":
            return
        f = self.doc.features[i]
        sig = sketch_face.face_under(self.doc.part_before(i), f.sketch) if f.datum_ref < 0 else None
        if sig is None:
            self.statusBar().showMessage(f"{f.name or 'The sketch'} doesn't lie on a flat face of the part before it.", 6000)
            return
        self._settle_session()
        self._push_undo()
        f.ref_sigs = [sig]
        f.version += 1
        if self.rebuild():
            self.statusBar().showMessage(f"{f.name or 'The sketch'} now moves with the face it is on.", 5000)

    def leave_face(self, i: int | None):
        """Sketch step i stays where it is, whatever its face does."""
        if i is None or self.mode != "model" or self.doc.features[i].kind != "sketch":
            return
        f = self.doc.features[i]
        if not f.ref_sigs:
            return
        self._settle_session()
        self._push_undo()
        f.ref_sigs = []
        f.version += 1
        if self.rebuild() and i not in self.doc.errors:
            self.statusBar().showMessage(f"{f.name or 'The sketch'} stays where it is now.", 5000)

    # ---- dragging rows
    def _rows_moved(self, *_):
        """A row was dragged in the panel. Acted on once the drop has finished (several rows dragged
        arrive as several moves: they are taken together)."""
        if not getattr(self, "_drag_pending", False):
            self._drag_pending = True
            QTimer.singleShot(0, self._drag_done)

    def _drag_done(self):
        self._drag_pending = False
        rows = []
        for r in range(self.features.count()):
            item = self.features.item(r)
            i, fid = self._step_of(item), self._folder_of(item)
            rows.append(("step", i) if i is not None else ("folder", fid) if fid is not None else ("marker",))
        self._apply_drag(rows)

    def _apply_drag(self, rows: list[tuple]):
        """The panel's rows are now in this order (entries as in _layout): the bar sets how many steps
        apply, steps that moved move in the history (joining a folder they were dropped inside), and
        a folder row that moved takes its steps with it."""
        steps = [e[1] for e in rows if e[0] == "step"]
        marker = sum(1 for e in rows[:rows.index(("marker",))] if e[0] == "step")
        n = len(steps)
        if steps != list(range(n)):
            moved = set(steps) - _kept(steps)
            if not self._reorder(steps, moved, steps.index(min(moved, key=steps.index))):
                return
        else:
            for p, e in enumerate(rows):
                if e[0] != "folder":
                    continue
                inside = self.doc.folder_steps(e[1])
                if p + 1 < len(rows) and rows[p + 1] == ("step", inside[0]):
                    continue
                j = sum(1 for x in rows[:p] if x[0] == "step" and x[1] not in inside)
                if j != inside[0]:
                    self.move_folder(e[1], j)
                    return
        if marker != self.doc.applied:
            self.roll_to(marker)
        else:
            self.refresh()

    # ---- the rollback bar
    def roll_to(self, n: int | None):
        """Put the rollback marker after the first n steps (None: the end): the model is shown as it
        was then, and new steps are added there. One undo step."""
        self._settle_session()
        if self.mode != "model":
            self.refresh()
            return
        self._push_undo()
        self.doc.set_rollback(n)
        self.rebuild()
        left = len(self.doc.features) - self.doc.applied
        self.statusBar().showMessage(
            f"Rolled back: {left} step{'s' if left != 1 else ''} not applied. New steps are added at the bar."
            if left else "All steps applied.", 6000)

    def roll_to_current(self):
        i = self._current_step()
        if i is not None:
            self.roll_to(i + 1)

    # ---- moving steps and folders
    def move_feature_by(self, step: int):
        fid = self._folder_of(self.features.currentItem())
        if fid is not None:
            inside = self.doc.folder_steps(fid)
            k = inside[0] - 1 if step < 0 else inside[-1] + 1
            if not 0 <= k < len(self.doc.features):
                return
            g = self.doc.features[k].folder  # past a whole folder at once
            jump = len(self.doc.folder_steps(g)) if g else 1
            self.move_folder(fid, inside[0] + (jump if step > 0 else -jump))
            return
        i = self._current_step()
        if i is not None and 0 <= i + step < len(self.doc.features):
            self.move_feature(i, i + step)

    def move_feature(self, i: int, j: int) -> bool:
        """Move history step i to position j. Refused (the panel put back as it was) when a step would
        come before a sketch it is built from, or the move would make a step fail that didn't."""
        if i == j:
            self.refresh()
            return False
        order = list(range(len(self.doc.features)))
        order.insert(j, order.pop(i))
        if not self._reorder(order, {i}, j):
            return False
        self.statusBar().showMessage(f"Moved step {i} to {j}.", 4000)
        return True

    def move_folder(self, fid: str, j: int) -> bool:
        """Move a folder's steps together so its first step lands at j (among the other steps)."""
        inside = self.doc.folder_steps(fid)
        rest = [k for k in range(len(self.doc.features)) if k not in inside]
        j = max(0, min(j, len(rest)))
        if not self._reorder(rest[:j] + inside + rest[j:], (), None):
            return False
        self.features.setCurrentRow(self._folder_row(fid))
        self.statusBar().showMessage(f"Moved {self.doc.folders[fid]['name']}.", 4000)
        return True

    def _reorder(self, order: list[int], moved, select: int | None) -> bool:
        """Put the steps in `order` (old indices). Refused (the panel put back as it was) when a step
        would come before a sketch it is built from, or a step would fail that didn't."""
        self._settle_session()
        if self.mode != "model" or order == list(range(len(order))):
            self.refresh()
            return False
        why = self.doc.reorder_check(order)
        if why:
            self.refresh()
            self.statusBar().showMessage(f"Can't move it there: {why}.", 8000)
            return False
        failing = {id(self.doc.features[k]) for k in self.doc.errors}
        folders = ({k: dict(v) for k, v in self.doc.folders.items()}, [f.folder for f in self.doc.features])
        self._push_undo()
        self.doc.reorder(order, moved)
        self._clear_sketch_history()
        if not self.rebuild():
            return False
        broken = [k for k in self.doc.errors if id(self.doc.features[k]) not in failing]
        if broken:
            k = broken[0]
            msg, f = self.doc.errors[k], self.doc.features[k]
            at = {old: new for new, old in enumerate(order)}
            self.doc._renumber([at[m] for m in range(len(order))])
            self.doc.folders = folders[0]
            for g, fid in zip(self.doc.features, folders[1]):
                g.folder = fid
            self._undo.pop()
            self.rebuild()
            self.statusBar().showMessage(
                f"Can't move it there: {f.name or f.kind} would fail ({msg}). Left as it was.", 8000)
            return False
        if select is not None:
            self.features.setCurrentRow(self._row_of(select))
        return True

    # ---- folders
    def _picked_steps(self) -> list[int]:
        """The steps selected in the panel (a folder row stands for all its steps)."""
        out = set()
        for item in self.features.selectedItems() or [self.features.currentItem()]:
            if self._step_of(item) is not None:
                out.add(self._step_of(item))
            elif self._folder_of(item) is not None:
                out |= set(self.doc.folder_steps(self._folder_of(item)))
        return sorted(out)

    def group_steps(self, steps=None, name: str = "") -> str | None:
        """Put the selected steps (next to each other) in a new folder, and start naming it."""
        self._settle_session()
        steps = self._picked_steps() if steps is None else steps
        if not steps:
            self.statusBar().showMessage("Select the steps to put in a folder (Shift- or Ctrl-click).", 6000)
            return None
        self._push_undo()
        try:
            fid = self.doc.group(steps, name)
        except ValueError as e:
            self._undo.pop()
            self.statusBar().showMessage(f"Can't group them: {e}.", 8000)
            return None
        self.mark_dirty()
        self.refresh()
        self.features.setCurrentRow(self._folder_row(fid))
        if not name:
            self.rename_feature()
        return fid

    def ungroup_folder(self, fid: str | None = None):
        item = self.features.currentItem()
        if fid is None:
            fid = self._folder_of(item)
        if fid is None and self._step_of(item) is not None:
            fid = self.doc.features[self._step_of(item)].folder or None
        if fid is None:
            return
        self._push_undo()
        self.doc.ungroup(fid)
        self.mark_dirty()
        self.refresh()

    def toggle_folder(self, fid: str):
        """Fold or unfold a folder (saved with the project, not an undo step)."""
        folder = self.doc.folders[fid]
        folder["open"] = not folder["open"]
        self.mark_dirty()
        self.refresh()
        self.features.setCurrentRow(self._folder_row(fid))

    # ---- names
    def rename_feature(self, i: int | None = None):
        """Edit step i's (or the selected folder's) name in place in the panel."""
        fid = self._folder_of(self.features.currentItem()) if i is None else None
        if fid is not None:
            item = self.features.item(self._folder_row(fid))
            self._renaming = ("folder", fid)
            text = self.doc.folders[fid]["name"]
        else:
            i = self._current_step() if i is None else i
            if i is None or not 0 <= i < len(self.doc.features):
                return
            f, item = self.doc.features[i], self.features.item(self._row_of(i))
            self._renaming = i
            text = f.name or f.kind.capitalize()
        self.features.blockSignals(True)
        item.setText(text)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        self.features.blockSignals(False)
        self.features.setCurrentItem(item)
        self.features.editItem(item)

    def _finish_rename(self, *_):
        i, self._renaming = self._renaming, None
        if isinstance(i, tuple):
            fid = i[1]
            if fid not in self.doc.folders:
                return
            name = self.features.item(self._folder_row(fid)).text().strip()
            if name and name != self.doc.folders[fid]["name"]:
                self._push_undo()
                self.doc.folders[fid]["name"] = name
                self.mark_dirty()
            self.refresh()
            return
        if i is None or i >= len(self.doc.features):
            return
        f = self.doc.features[i]
        name = self.features.item(self._row_of(i)).text().strip()
        if name == (f.name or f.kind.capitalize()) or (not name and f.kind == "sketch"):
            self.refresh()  # unchanged (a sketch always keeps a name)
            return
        self._push_undo()
        f.name = name
        self.mark_dirty()
        self.refresh()

    # ---- switching off and deleting
    def toggle_layer(self, item):
        if self._renaming is not None:
            return  # the name being typed, not the check box
        fid = self._folder_of(item)
        steps = self.doc.folder_steps(fid) if fid is not None else [self._step_of(item)]
        if steps == [None] or not steps:
            return
        on = item.checkState() != Qt.Unchecked
        self._push_undo()
        rebuild = False
        for i in steps:
            f = self.doc.features[i]
            if f.visible == on:
                continue
            f.visible = on
            if f.kind != "sketch":
                f.version += 1
                rebuild = True
        if rebuild:
            self.rebuild()
        else:
            self.view.overlay_sketches = self._shown_sketches()
            self.mark_dirty()
            self._update_regions()
            if fid is not None:
                self.refresh()

    def delete_feature(self):
        fid = self._folder_of(self.features.currentItem())
        if fid is not None:  # the folder and its steps
            self._push_undo()
            for k in reversed(self.doc.folder_steps(fid)):
                if k < len(self.doc.features):
                    self.doc.delete(k)
            self._clear_sketch_history()
            self.rebuild()
            return
        i = self._current_step()
        if i is None:
            return
        self._push_undo()
        self.doc.delete(i)
        self._clear_sketch_history()
        self.rebuild()
