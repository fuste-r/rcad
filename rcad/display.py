"""How the model is drawn: shaded with its edges, shaded only, hidden lines (edges, with the ones
behind faces dashed), or wireframe; and smooth or flat shading of curved faces. Kept between runs."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QActionGroup

STYLES = {
    "shaded_edges": "Shaded with edges",
    "shaded": "Shaded",
    "hidden_lines": "Hidden lines (edges behind dashed)",
    "wireframe": "Wireframe",
    "rendered": "Rendered (materials, lights and a shadow)",
}
DEFAULT = "shaded_edges"


def load() -> tuple[str, bool, bool]:
    """(the style, smooth shading, flat lines muted)"""
    s = QSettings("rcad", "rcad")
    style = str(s.value("display/style", DEFAULT))
    def on(key, default):
        return str(s.value(key, default)).lower() in ("true", "1")
    return (style if style in STYLES else DEFAULT), on("display/smooth", "true"), on("display/mute_flat", "false")


def smooth_normals(verts: np.ndarray, tris: np.ndarray, tri_normals: np.ndarray, tri_face=None) -> np.ndarray:
    """Per-corner normals (one per corner of each triangle, as drawn) averaged, by area, over the
    triangles of the same face meeting at that spot. Only a face's own triangles count, so a curved
    face shades smoothly (across its seam too) while the edges between faces stay sharp."""
    tris = np.asarray(tris, np.int64)
    tri = np.asarray(verts, float)[tris]
    weighted = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # area-weighted normal
    sign = np.sign(np.einsum("ij,ij->i", weighted, tri_normals))[:, None]  # (same way round as drawn)
    face = np.zeros(len(tris)) if tri_face is None else np.asarray(tri_face, float)
    corners = tri.reshape(-1, 3)
    keys = np.c_[np.repeat(face, 3), np.round(corners / 1e-5)]
    _, spot = np.unique(keys, axis=0, return_inverse=True)
    spot = spot.reshape(-1)
    acc = np.zeros((spot.max() + 1, 3))
    np.add.at(acc, spot, np.repeat(weighted * sign, 3, axis=0))
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(acc[spot], dtype=np.float32)


class DisplayMixin:
    """The ◩ Display menu on the model's tool line. Expects self.view (Viewport)."""

    def display_actions(self) -> list:
        group = QActionGroup(self)
        self.display_style_actions = {}
        out = []
        for key, text in STYLES.items():
            a = QAction(text, self, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self.set_display(style=k))
            group.addAction(a)
            self.display_style_actions[key] = a
            out.append(a)
        self.smooth_action = QAction("Smooth shading", self, checkable=True)
        self.smooth_action.setToolTip("Shade curved faces smoothly (off: show their facets)")
        self.smooth_action.triggered.connect(lambda on: self.set_display(smooth=on))
        self.flat_lines_action = QAction("Mute flat lines", self, checkable=True)
        self.flat_lines_action.setToolTip("Don't draw the lines where the surface hardly bends: the ones all over an "
                                          "imported mesh, and where a fillet runs into a face")
        self.flat_lines_action.triggered.connect(lambda on: self.set_display(mute_flat=on))
        self.show_lines_action = QAction("Show all lines", self)
        self.show_lines_action.setToolTip("Draw every line again: the ones you muted (select edges, then ⋯ → Mute lines) "
                                          "and the flat ones")
        self.show_lines_action.triggered.connect(lambda: self.show_all_lines())
        self.var_tags_action = QAction("Variable tags", self, checkable=True, checked=True)
        self.var_tags_action.setToolTip("Show a tag wherever a variable acts on the model (click it to type a "
                                        "value, drag it sideways to change it)")
        self.var_tags_action.triggered.connect(self.set_variable_tags)
        self.save_image_action = QAction("📷 Save image…", self)
        self.save_image_action.setToolTip("Save the view as a picture (PNG or JPEG), without the view cube and axes; "
                                          "Rendered style makes it look its best")
        self.save_image_action.triggered.connect(lambda: self.save_view_image())
        self.draft_action = QAction("📐 Draft analysis…", self)
        self.draft_action.setToolTip("Colour the faces by their draft to a pull direction (for moulding): enough, "
                                     "needing more, or undercut")
        self.draft_action.triggered.connect(lambda: self.analyse("draft"))
        self.overhang_action = QAction("🖨 Overhang analysis…", self)
        self.overhang_action.setToolTip("Colour the faces that would need support when 3D printed, and the ones on "
                                        "the build plate")
        self.overhang_action.triggered.connect(lambda: self.analyse("overhang"))
        self.thickness_action = QAction("▥ Wall thickness…", self)
        self.thickness_action.setToolTip("Colour the faces whose wall is thinner than you need (for printing or "
                                         "moulding), and say how thin the thinnest is")
        self.thickness_action.triggered.connect(lambda: self.analyse("thickness"))
        self.clearance_action = QAction("↔ Clearance…", self)
        self.clearance_action.setToolTip("Colour the faces facing another across a gap narrower than you need "
                                         "(between bodies, or in a slot), and say how narrow the narrowest is")
        self.clearance_action.triggered.connect(lambda: self.analyse("clearance"))
        out += [None, self.smooth_action, self.flat_lines_action, self.show_lines_action, self.var_tags_action, None, self.draft_action, self.overhang_action,
                self.thickness_action, self.clearance_action, None, self.save_image_action]
        self._sync_display_menu()
        return out

    def _sync_display_menu(self):
        if not hasattr(self, "smooth_action"):
            return
        for key, a in self.display_style_actions.items():
            a.setChecked(self.view.style == key)
        self.smooth_action.setChecked(self.view.smooth)
        self.flat_lines_action.setChecked(self.view.mute_flat)

    def set_variable_tags(self, on: bool):
        self.show_variable_tags = bool(on)
        self._var_key = None
        self.view.update()

    def set_display(self, style: str | None = None, smooth: bool | None = None, save: bool = True,
                    mute_flat: bool | None = None):
        self.view.set_display(style, smooth, mute_flat)
        if save:
            s = QSettings("rcad", "rcad")
            s.setValue("display/style", self.view.style)
            s.setValue("display/smooth", self.view.smooth)
            s.setValue("display/mute_flat", self.view.mute_flat)
        self._sync_display_menu()
