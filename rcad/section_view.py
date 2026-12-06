"""Section view: the model cut open on screen along a plane, the cut faces capped and hatched in
each body's colour. Only how the model is shown: the history and the exports don't change.

`view.section` is None or {"origin", "normal"}: the normal points at the part cut away."""
from __future__ import annotations

import numpy as np
from OpenGL import GL

from .tool_bar import Choice, Number

HANDLE_PX = 12  # how near (screen pixels) a press must be to the arrow's tip to drag it


# -- geometry
def frame(normal):
    """Two unit vectors across the plane."""
    n = np.asarray(normal, float)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def cut_away(section, pts) -> np.ndarray:
    """Which points (N, 3) lie on the side cut away."""
    o, n = np.asarray(section["origin"], float), np.asarray(section["normal"], float)
    return (np.asarray(pts, float) - o) @ n > 1e-7


def centre_and_size(view):
    """Where on the plane the cap and handle go (the model's middle, moved onto the plane) and the
    model's size."""
    s = view.section
    o, n = np.asarray(s["origin"], float), np.asarray(s["normal"], float)
    if len(view._verts):
        lo, hi = view._verts.min(0).astype(float), view._verts.max(0).astype(float)
        mid, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    else:
        mid, size = o, 50.0
    return mid - float((mid - o) @ n) * n, max(size, 1.0)


def handle(view):
    """(base, tip) of the arrow that drags the plane, in world space."""
    c, size = centre_and_size(view)
    n = np.asarray(view.section["normal"], float)
    return c, c + n * max(0.18 * size, view.camera.dist * 0.08)


def near_handle(view, x, y) -> bool:
    if view.section is None:
        return False
    tip = view.camera.project(handle(view)[1].reshape(1, 3), view.width(), view.height())[0]
    return not np.isnan(tip).any() and float(np.hypot(tip[0] - x, tip[1] - y)) <= HANDLE_PX


def drag_amount(view, start, end) -> float:
    """How far (mm, along the normal) a drag from screen point start to end moves the plane."""
    base, tip = handle(view)
    w, h = view.width(), view.height()
    a, b = view.camera.project(np.array([base, tip]), w, h)[:, :2]
    s = b - a
    length = float(np.linalg.norm(tip - base))
    d2 = float(s @ s)
    if d2 < 1e-6:
        return 0.0
    move = np.array([end[0] - start[0], end[1] - start[1]], float)
    return float(move @ s) / d2 * length


# -- drawing
def clip_on(view):
    s = view.section
    if s is None:
        return
    o, n = np.asarray(s["origin"], float), np.asarray(s["normal"], float)
    GL.glClipPlane(GL.GL_CLIP_PLANE0, (*(-n), float(n @ o)))  # keeps where -n.(p - o) >= 0
    GL.glEnable(GL.GL_CLIP_PLANE0)


def clip_off():
    GL.glDisable(GL.GL_CLIP_PLANE0)


def _body_indices(view) -> dict:
    """Vertex indices of each body's triangles (cached per mesh)."""
    key = (id(view.mesh), len(view._tri_body))
    if getattr(view, "_section_cache", (None,))[0] != key:
        out = {}
        for b in np.unique(view._tri_body):
            tris = np.where(view._tri_body == b)[0]
            out[int(b)] = (tris[:, None] * 3 + np.arange(3)).ravel().astype(np.uint32)
        view._section_cache = (key, out)
    return view._section_cache[1]


def draw_caps(view, colours):
    """Fill each body's cut with its colour and hatch it: the body is drawn (clipped) into the
    stencil buffer, flipping a bit per layer, so the plane is inside the body where the bit is
    left on."""
    if view.section is None or not len(view._verts):
        return
    if not GL.glGetIntegerv(GL.GL_STENCIL_BITS):
        return  # no stencil buffer: the model is cut open but not capped
    c, size = centre_and_size(view)
    u, v = frame(view.section["normal"])
    corners = [c + (su * u + sv * v) * size for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    hidden = set(getattr(view, "hidden_bodies", ()) or ())
    GL.glDisable(GL.GL_LIGHTING)
    GL.glEnable(GL.GL_STENCIL_TEST)
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
    GL.glVertexPointer(3, GL.GL_FLOAT, 0, view._verts)
    for b, idx in _body_indices(view).items():
        if b in hidden or not len(idx):
            continue
        GL.glClear(GL.GL_STENCIL_BUFFER_BIT)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glStencilFunc(GL.GL_ALWAYS, 0, 1)
        GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_INVERT)
        clip_on(view)
        GL.glDrawElements(GL.GL_TRIANGLES, len(idx), GL.GL_UNSIGNED_INT, idx)
        clip_off()
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glStencilFunc(GL.GL_EQUAL, 1, 1)
        GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_KEEP)
        col = np.asarray(colours[idx[0]][:3], float) if colours is not None and len(colours) else np.full(3, 0.6)
        GL.glColor3f(*(col * 0.8))
        GL.glBegin(GL.GL_QUADS)
        for p in corners:
            GL.glVertex3f(*p)
        GL.glEnd()
        GL.glColor3f(*(col * 0.45))
        GL.glLineWidth(1.2)
        GL.glDisable(GL.GL_DEPTH_TEST)  # (on the cap, which is already in front where it shows)
        step = size / 40
        GL.glBegin(GL.GL_LINES)
        for k in range(-80, 81):  # 45° lines across the cap
            a = c + (u + v) / 2 * size * 2 + (u - v) * k * step / 1.414
            GL.glVertex3f(*(a - (u + v) * size * 2))
            GL.glVertex3f(*a)
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
    GL.glDisable(GL.GL_STENCIL_TEST)
    GL.glEnable(GL.GL_LIGHTING)


def draw_plane(view):
    """The cut's outline and the arrow that drags it."""
    if view.section is None or view.sketch is not None:
        return
    c, size = centre_and_size(view)
    u, v = frame(view.section["normal"])
    base, tip = handle(view)
    GL.glDisable(GL.GL_LIGHTING)
    GL.glColor3f(*view.theme.edge_hover)
    GL.glEnable(GL.GL_LINE_STIPPLE)
    GL.glLineStipple(2, 0x3333)
    GL.glLineWidth(1.5)
    GL.glBegin(GL.GL_LINE_LOOP)
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        GL.glVertex3f(*(c + (su * u + sv * v) * size * 0.6))
    GL.glEnd()
    GL.glDisable(GL.GL_LINE_STIPPLE)
    GL.glDisable(GL.GL_DEPTH_TEST)
    GL.glLineWidth(2.5)
    GL.glBegin(GL.GL_LINES)
    GL.glVertex3f(*base)
    GL.glVertex3f(*tip)
    GL.glEnd()
    GL.glEnable(GL.GL_POINT_SMOOTH)
    GL.glPointSize(11)
    GL.glBegin(GL.GL_POINTS)
    GL.glVertex3f(*tip)
    GL.glEnd()
    GL.glPointSize(1)
    GL.glLineWidth(1)
    GL.glDisable(GL.GL_POINT_SMOOTH)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glEnable(GL.GL_LIGHTING)


# -- the tool
WORLD = {"XY": (0.0, 0.0, 1.0), "XZ": (0.0, 1.0, 0.0), "YZ": (1.0, 0.0, 0.0)}


class SectionMixin:
    """Mixed into MainWindow: ◧ Section opens the settings; the cut stays on after ✓ until ✕,
    the button again, or Esc with nothing selected."""

    def _section_picked(self):
        """(origin, normal) of a plane or one flat face that is selected, else None."""
        v, m = self.view, self.doc.mesh
        if v.sel_plane is not None:
            o, n, *_ = v.plane_frame(v.sel_plane)
            return np.asarray(o, float), np.asarray(n, float)
        if m is not None and len(v.sel_faces) == 1 and not v.sel_edges:
            f = next(iter(v.sel_faces))
            if 0 <= f < len(m.faces) and m.faces[f].normal is not None:
                return np.asarray(m.faces[f].center, float), np.asarray(m.faces[f].normal, float)
        return None

    def _model_middle(self) -> np.ndarray:
        part = self.doc.part
        if part is None:
            return np.zeros(3)
        c = part.bounding_box().center()
        return np.array([c.X, c.Y, c.Z], float)

    def section_view(self):
        """◧ Section: open the cut's settings (plane, where along it, which side shows)."""
        if self.mode != "model":
            return
        getattr(self, "tutorial_note", lambda _n: None)("section")
        self._settle_session()
        s = dict(getattr(self, "_section_settings", None) or {})
        picked = self._section_picked()
        if picked is not None:
            s = {"plane": "picked", "offset": 0.0, "flip": "off", "base": picked}
        elif not s:
            s = {"plane": "XY", "offset": float(self._model_middle() @ WORLD["XY"]), "flip": "off"}
        base = s.get("base")
        planes = ([("picked", "Selected")] if base is not None else []) + [(k, k) for k in WORLD]

        def place(values):
            plane, off = values["plane"], values["offset"]
            if plane == "picked":
                o, n = (np.asarray(x, float) for x in base)
                o = o + n * off
            else:
                n = np.asarray(WORLD[plane])
                o = n * off
            if values["flip"] == "on":
                n = -n
            self.view.section = {"origin": o, "normal": n}
            self._section_settings = {"plane": plane, "offset": off, "flip": values["flip"], "base": base}
            self.view.update()

        def preview(values):
            if values["plane"] != current["plane"] and values["plane"] != "picked":
                values["offset"] = float(self._model_middle() @ WORLD[values["plane"]])
                field = self.tool_bar.fields["offset"]
                field.blockSignals(True)
                field.set_value(values["offset"])
                field.blockSignals(False)
            current["plane"] = values["plane"]
            place(values)
            return None

        def restore():  # ✕: the cut goes away
            self.view.section = None
            self.view.update()
            self.statusBar().showMessage("Section off.", 3000)

        current = {"plane": s["plane"]}
        items = [Choice("plane", "Plane", planes, s["plane"]),
                 Number("offset", "At", s["offset"], lo=-1e5, hi=1e5),
                 Choice("flip", "Flip", [("off", "Off"), ("on", "On")], s["flip"])]
        self._open_session("Section", items, preview, lambda: None, restore,
                           lambda: self.statusBar().showMessage(
                               "Section on: ◧ Section again to change it, Esc to turn it off.", 5000))

    def section_off(self):
        self.view.section = None
        self.view.update()

    def drag_section(self, amount: float):
        """The plane's arrow was dragged: move the cut `amount` mm along its normal."""
        if self.view.section is None:
            return
        s = self._section_settings
        sign = -1.0 if s["flip"] == "on" else 1.0
        offset = s["offset"] + sign * amount
        bar = self.tool_bar
        if self._session is not None and bar.active and "offset" in bar.fields and "flip" in bar.choices:
            bar.fields["offset"].set_value(offset)  # previews through the bar
        else:
            s["offset"] = offset
            o = np.asarray(self.view.section["origin"], float)
            self.view.section = {"origin": o + np.asarray(self.view.section["normal"], float) * amount,
                                 "normal": self.view.section["normal"]}
            self.view.update()
