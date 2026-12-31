"""Create → Standard part…: an ISO screw, nut, washer, dowel pin or ball bearing (see library) put in
as a component. With a hole's round edge selected it goes into that hole (a screw's head or a nut on
the rim, its shank down the hole); otherwise beside the model. Then the component's settings bar
moves and turns it, and changes its size and length (a double-click on its step does too).

Into a hole it can go into every hole like it at once (as wide, the same way in, on the same face: a
bolt pattern), one step for them all; a screw can have a washer under its head, and a washer and nut
on the far side of a hole that goes right through (its length made long enough). Each is a step of
its own (all of them one undo step)."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel

from . import imports, library, threads, windows
from .assembly import GAP
from .kernel import Feature


class LibraryTool:
    """The standard parts of one main window (`win.library_tool`)."""

    def __init__(self, win):
        self.win = win
        self.last = library.new_part()  # (the part picked last time)
        self.dialog: QDialog | None = None
        self.kind: QComboBox | None = None
        self.size: QComboBox | None = None
        self.length: QComboBox | None = None
        self.where: QLabel | None = None
        self.threads: QCheckBox | None = None
        self.every: QCheckBox | None = None
        self.washer: QCheckBox | None = None
        self.nut: QCheckBox | None = None
        self._hole = None  # (centre, way in) of the selected hole, while the picker is open

    # -- the picker
    def open(self) -> QDialog:
        self.win._settle_session()
        if self.dialog is None:
            self._build()
        hole = self._hole = self.hole()
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(list(library.KINDS).index(self.last["kind"]))
        self.kind.blockSignals(False)
        self._fill_sizes(self._fitting() or self.last["size"], self.last["length"])
        self.threads.setChecked(bool(self.last.get("threads")))
        fit = self._fitting()
        self.where.setText((f"It goes into the selected hole (Ø{2 * self._hole_r():.4g}: {fit} fits it)." if fit
                            else "It goes into the selected hole.") if hole else
                           "Select a hole's round edge first to put it in that hole; otherwise it goes beside "
                           "the model.")
        like = self.like() if hole else []
        self.every.setText(f"Into every hole like it ({len(like) + 1} holes)" if like else "Into every hole like it")
        self.every.setEnabled(bool(like))
        self.every.setChecked(bool(like) and bool(self.last.get("every")))
        self._enable_stack()
        self.dialog.show()
        self.dialog.raise_()
        return self.dialog

    def _build(self):
        d = QDialog(self.win)
        d.setWindowTitle("Standard part")
        form = QFormLayout(d)
        self.kind = QComboBox(d)
        for word in library.KINDS.values():
            self.kind.addItem(word)
        self.kind.currentIndexChanged.connect(lambda _k: self._fill_sizes(self._fitting()))
        form.addRow("Part", self.kind)
        self.size = QComboBox(d)
        self.size.currentIndexChanged.connect(lambda _k: self._fill_lengths())
        form.addRow("Size", self.size)
        self.length = QComboBox(d)
        self.length.setEditable(True)
        self.length.setToolTip('A standard length, or type any: mm (20), or inches with a " (3/4")')
        form.addRow("Length", self.length)
        self.threads = QCheckBox("Threads (cut on the shank or in the nut: slower)", d)
        form.addRow(self.threads)
        self.every = QCheckBox("Into every hole like it", d)
        self.every.setToolTip("Holes as wide as this one, going in the same way, on the same face (a bolt pattern): "
                              "a part in each, one step for them all")
        form.addRow(self.every)
        self.washer = QCheckBox("A washer under the head", d)
        form.addRow(self.washer)
        self.nut = QCheckBox("A nut on the far side (with its washer)", d)
        self.nut.setToolTip("For a hole that goes right through: the screw made long enough to reach")
        form.addRow(self.nut)
        self.where = QLabel(d)
        windows.quiet(self.where)
        form.addRow(self.where)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, d)
        buttons.button(QDialogButtonBox.Ok).setText("Insert")
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(d.reject)
        form.addRow(buttons)
        windows.dress(d)
        self.dialog = d

    def _fitting(self) -> str | None:
        """The size of the part picked that fits the selected hole (None: no hole, or none fits)."""
        if self._hole is None:
            return None
        try:
            return library.fits_hole(self._kind(), 2 * self._hole_r())
        except (StopIteration, IndexError, AttributeError):
            return None

    def _kind(self) -> str:
        return list(library.KINDS)[max(self.kind.currentIndex(), 0)]

    def _fill_sizes(self, size: str | None = None, length: float | None = None):
        kind = self._kind()
        names = library.sizes(kind)
        self.size.blockSignals(True)
        self.size.clear()
        self.size.addItems(names)
        self.size.setCurrentIndex(names.index(size) if size in names else
                                  names.index(library.new_part(kind)["size"]))
        self.size.blockSignals(False)
        self._fill_lengths(length)

    def _fill_lengths(self, length: float | None = None):
        kind, size = self._kind(), self.size.currentText()
        ls = library.lengths(kind, size)
        self.length.clear()
        self.length.addItems([library.length_words(size, x) for x in ls])
        self.length.setEnabled(bool(ls))
        self.threads.setEnabled(kind in library.THREADED)
        self._enable_stack()
        if ls:
            want = length if length else library.new_part(kind, size)["length"]
            self.length.setCurrentText(library.length_words(size, want))

    def _enable_stack(self):
        if self.washer is None:
            return
        screw = self._kind() in ("hex_screw", "socket_screw") and self._hole is not None
        self.washer.setEnabled(screw)
        deep = self._through() if screw else None
        self.nut.setEnabled(deep is not None)
        if not screw:
            self.washer.setChecked(False)
        if deep is None:
            self.nut.setChecked(False)

    def _through(self) -> float | None:
        if self._hole is None:
            return None
        return library.through(self.win.doc.part, *self._hole, self._hole_r())

    def _hole_r(self) -> float:
        mesh = self.win.doc.mesh
        return float(mesh._edge_shapes[next(iter(self.win.view.sel_edges))].radius)

    def like(self) -> list[list]:
        """The centres of the other holes like the selected one (leaving out those a standard part is in
        already)."""
        hole = self._hole if self._hole is not None else self.hole()
        if hole is None:
            return []
        edge = self.win.doc.mesh._edge_shapes[next(iter(self.win.view.sel_edges))]
        taken = self.filled()
        return [c for c in library.like_holes(self.win.doc.part, edge, *hole)
                if not any(np.linalg.norm(np.asarray(c, float) - t) < 1e-3 for t in taken)]

    def filled(self) -> list[np.ndarray]:
        """Where the standard parts already put into holes sit (each "at" and "also")."""
        out = []
        for i, f in enumerate(self.win.doc.features[:self.win.doc.applied]):
            spec = (f.imported or {}).get("library") if f.kind == "component" and f.visible else None
            if spec and spec.get("at") is not None and i not in self.win.doc.errors:
                out += [np.asarray(p, float) for p in [spec["at"]] + list(spec.get("also", []))]
        return out

    def _ok(self):
        try:
            length = library.parse_length(self.length.currentText()) if self.length.isEnabled() else None
        except (ValueError, ZeroDivisionError):
            self.where.setText('Type the length in mm (20), or in inches with a " (3/4").')
            return
        if length is not None and length <= 0:
            self.where.setText("The length must be more than 0.")
            return
        self.dialog.accept()
        self.insert(self._kind(), self.size.currentText(), length,
                    self.threads.isChecked() and self.threads.isEnabled(),
                    every=self.every.isChecked() and self.every.isEnabled(),
                    washer=self.washer.isChecked() and self.washer.isEnabled(),
                    nut=self.nut.isChecked() and self.nut.isEnabled())

    # -- putting it in
    def hole(self) -> tuple[list, list] | None:
        """(centre, way into the material) of the hole whose round edge is selected, or None."""
        win = self.win
        edges, mesh = win.view.sel_edges, win.doc.mesh
        if len(edges) != 1 or mesh is None or win.doc.part is None:
            return None
        e = next(iter(edges))
        try:
            return library.on_hole(win.doc.part, mesh._edge_shapes[e])
        except (IndexError, AttributeError, ValueError):
            return None

    def insert(self, kind: str, size: str, length: float | None = None, threads: bool = False,
               every: bool = False, washer: bool = False, nut: bool = False) -> Feature:
        """Put the part in as a component (into the selected hole if there is one) and open its
        settings bar to move it. Into a hole: `every` hole like it too, a screw with a `washer` under its
        head and a `nut` (and washer) on the far side: then all at once, one undo step."""
        p = library.new_part(kind, size, length, threads)
        hole = self.hole()
        self.last = {**p, "every": every}
        if hole is not None:
            p["at"], p["dir"] = hole
        if hole is not None and (every or washer or nut):
            return self._stack(p, every, washer, nut)
        f = Feature("component", library.describe(p), imported=library.component_data(p))
        part = self.win.doc.part
        if hole is None and part is not None:  # beside the model, not inside it
            here, it = part.bounding_box(), imports.unpack(f.imported["brep"]).bounding_box()
            f.offset = (round(here.max.X + GAP - it.min.X, 3), 0.0, 0.0)
        self.win.assembly._component_session(f, "Standard part", new=True)
        return f

    def _stack(self, p: dict, every: bool, washer: bool, nut: bool) -> Feature:
        """The part in the hole (and every hole like it), with its washers and nut: each a step."""
        win = self.win
        self._hole = (p["at"], p["dir"])
        also = self.like() if every else []
        if also:
            p["also"] = also
        screw = p["kind"] in ("hex_screw", "socket_screw")
        parts = []
        size = p["size"]
        if screw and washer:
            w = library.new_part("washer", size)
            w.update(at=p["at"], dir=p["dir"], **({"also": also} if also else {}))
            parts.append(w)
            p["lift"] = library.SCREWS[size]["h"]
        deep = self._through() if screw and nut else None
        if deep is not None:
            way = np.asarray(p["dir"], float)
            far = (np.asarray(p["at"], float) + way * deep).round(6).tolist()
            far_also = [(np.asarray(c, float) + way * deep).round(6).tolist() for c in also]
            m = library.SCREWS[size]
            under = library.new_part("washer", size)
            under.update(at=far, dir=(-way).tolist(), **({"also": far_also} if far_also else {}))
            n = library.new_part("nut", size, threads=bool(p.get("threads")))
            n.update(at=far, dir=(-way).tolist(), lift=m["h"], **({"also": far_also} if far_also else {}))
            parts += [under, n]
            need = float(p.get("lift", 0.0)) + deep + m["h"] + m["m"] + 2 * threads.pitch(size)
            if p["length"] < need:  # long enough to reach through the nut
                longer = [x for x in library.lengths(p["kind"], size) if x >= need - 1e-9]
                p["length"] = longer[0] if longer else round(need, 1)
        parts.insert(0, p)
        win._push_undo()
        made = []
        for q in parts:
            f = Feature("component", library.describe(q) + (f" ×{1 + len(also)}" if also else ""),
                        imported=library.component_data(q))
            win.doc.add(f)
            made.append(f)
        win.rebuild()
        for f in made:
            win.assembly._name_component_bodies(f)
        win.mark_dirty()
        holes = f"{1 + len(also)} holes" if also else "the hole"
        win.statusBar().showMessage(f"{library.describe(p)} into {holes}"
                                    + (", with washers and nuts" if deep is not None else
                                       ", with washers" if washer else "") + ".", 6000)
        return made[0]
