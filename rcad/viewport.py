from __future__ import annotations

import math
import os

import numpy as np
from build123d import Vector
from OpenGL import GL
from PySide6.QtCore import QElapsedTimer, QRect, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QRubberBand, QToolButton, QWidget

from . import datum, display, gimbal, icons, muted_lines, navigation, viewcube
from .style import CARD, CARD_LINE, CARD_TEXT, DARK_UI, WARNING, ui
from .camera import between, Camera, FOV_TAN, point_segment_dist, ray_plane, ray_triangles
from .kernel import MeshData
from .sketch import Sketch
from .theme import LIGHT, Theme
from .units import MM, Unit
from . import reference_images_gl, rendering, section_view
from .gpu_pick import MIN_TRIANGLES, EdgeMap, PickMap

from .gl_buffers import Buffers, draw_strips, plane_points
from .touch import TouchMixin
from .value_box import ValueBox, format_angle

DRAG_PX = 4
EDGE_REACH = 12  # pixels round the pointer an edge is looked for in (as far as _edge_hit looks)


class OperationButtons(QWidget):
    """Add · Cut · New body, beside the size of an extrude just dragged: shows which one the drag
    picked and changes it with a click."""
    chosen = Signal(str)
    CHOICES = [("add", "Add"), ("cut", "Cut"), ("new", "New body")]

    def __init__(self, parent):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.buttons = {}
        for key, text in self.CHOICES:
            b = QToolButton(self)
            b.setText(text)
            b.setIcon(icons.icon(icons.CHOICES[key], "#ffffff", "#ffffff"))
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip({"add": "Join it to the bodies it touches", "cut": "Take it away from the bodies",
                          "new": "Keep it a body of its own"}[key])
            b.clicked.connect(lambda _=False, k=key: (self.set_current(k), self.chosen.emit(k)))
            lay.addWidget(b)
            self.buttons[key] = b
        self.setStyleSheet(f"QToolButton {{ color: {CARD_TEXT}; background: {CARD}; border: 1px solid {CARD_LINE}; border-radius: 6px;"
                           f" padding: 3px 8px; }} QToolButton:hover {{ background: {DARK_UI.hover}; }}"
                           f"QToolButton:checked {{ background: {DARK_UI.accent}; border-color: {DARK_UI.accent}; color: #ffffff; }}")
        self.hide()

    def set_current(self, key: str):
        for k, b in self.buttons.items():
            b.setChecked(k == key)


class DimLabel(QLabel):
    """A dimension shown on the sketch: hover highlights what it measures, a click edits it,
    a right-click offers its menu. `cid` is the constraint's index in the sketch."""
    STYLE = "color: {fg}; background: {bg}; border: 1px solid {border}; border-radius: 5px;"

    def __init__(self, view: "Viewport", mark: bool = False):
        super().__init__(view)
        self.view = view
        self.cid = -1
        self.mark = mark  # a constraint mark (H, ∥, T, ...) rather than a dimension
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to change this dimension; right-click to delete it")
        self._look = None

    def set_look(self, look: str):
        """normal, hover (pointer over it), active (being edited, or a selected mark) or conflict."""
        dark = self.view.theme.name == "dark"
        if (look, dark) == self._look:
            return
        self._look = look, dark
        c, lit = ui(dark), "rgb({}, {}, {})".format(*(round(v * 255) for v in self.view.lit_color()))
        fg, bg, border = {"normal": (c.accent if self.mark else c.text, c.panel, c.line),
                          "hover": (c.accent if self.mark else c.text, c.panel, lit),
                          "active": ("#ffffff", lit, lit),
                          "conflict": ("#ffffff", WARNING, WARNING)}[look]
        size = " padding: 0px 3px; font-size: 10px; font-weight: 600;" if self.mark else " padding: 2px 6px;"
        self.setStyleSheet(self.STYLE.format(fg=fg, bg=bg, border=border) + size)
        self.adjustSize()  # the style changes the text's size

    @property
    def look(self) -> str | None:
        return None if self._look is None else self._look[0]

    def enterEvent(self, e):
        self.view.set_dim_hover(self.cid)
        super().enterEvent(e)

    def leaveEvent(self, e):
        if self.view.dim_hover == self.cid:
            self.view.set_dim_hover(None)
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        p = self.mapToParent(e.position().toPoint())
        if e.button() == Qt.LeftButton:
            (self.view.mark_clicked if self.mark else self.view.dim_clicked).emit(self.cid)
        elif e.button() == Qt.RightButton:
            self.view.dim_menu.emit(self.cid, float(p.x()), float(p.y()))
        e.accept()


def saved_planes() -> dict[str, set]:
    """The reference planes shown last time: {"model": names, "sketch": names}, less what was never chosen."""
    out = {}
    for where in ("model", "sketch"):
        said = QSettings("rcad", "rcad").value(f"planes/{where}")
        if said:
            names = said if isinstance(said, list) else str(said).split(",")
            out[where] = {str(n).strip() for n in names} & set(datum.PLANES)
    return out


class Viewport(TouchMixin, QOpenGLWidget):
    clicked = Signal(float, float, object, object)  # x, y, Qt.MouseButton, Qt.KeyboardModifier
    double_clicked = Signal(float, float, object)  # x, y, Qt.KeyboardModifier (left button)
    box_selected = Signal(float, float, float, float, object)  # x0, y0, x1, y1 (sorted), modifiers
    hovered = Signal(float, float)
    scrolled = Signal(float, float, int, object)  # x, y, angle delta, Qt.KeyboardModifier
    extrude_commit = Signal(float, tuple, tuple)  # distance_mm, center, normal
    gimbal_dragged = Signal(str, float, str)  # handle key, mm or degrees since picked up, "start" | "move" | "end"
    offset_commit = Signal(float, int)  # distance_mm, the curved face dragged out (> 0) or in
    region_extrude = Signal(float, object)  # distance_mm, the target region_drag returned
    region_arrow_clicked = Signal(object)  # a click (no drag) on the regions' arrow: the target region_drag returned
    operation_chosen = Signal(str)  # "add" | "cut" | "new": the operation picked beside a dragged extrude's size
    planes_toggled = Signal(bool)  # P: the reference planes were shown (True) or hidden
    construction_key = Signal()  # Q in a sketch: toggle construction geometry
    dim_clicked = Signal(int)  # a dimension on the sketch was clicked: its constraint index
    dim_menu = Signal(int, float, float)  # a dimension or mark was right-clicked: constraint index, view x, y
    mark_clicked = Signal(int)  # a constraint mark was clicked: its constraint index
    delete_key = Signal()  # Delete in a sketch
    sketch_mouse = Signal(str, float, float)  # phase ("press"|"move"|"release"), x, y
    fillet_commit = Signal(float, list, str)  # size_mm, [edge midpoints], "fillet" (push) | "chamfer" (pull)
    fillet_preview = Signal(float, list, str)  # live size_mm, [edge midpoints], kind
    fillet_cancel = Signal()  # Esc during a drag: undo the live fillet
    value_edit = Signal(str, float)  # kind ("extrude"|"fillet"|"chamfer"), new mm typed after the drag
    value_scrub = Signal(str, float)  # kind, live mm while the box left after a drag is scrubbed
    views_menu = Signal(object)  # the saved-views button under the cube was pressed: its global position
    section_dragged = Signal(float)  # the section plane's arrow was dragged this far (mm) along its normal

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)  # so a number typed mid-drag reaches keyPressEvent
        self._dim_labels: list[DimLabel] = []
        self.dim_hover: int | None = None  # constraint whose label the pointer is over
        self.dim_active: int | None = None  # constraint being edited in the settings bar
        self._mark_labels: list[DimLabel] = []
        self.show_marks = True  # constraint marks on the sketch
        self.marks_clickable = True  # off while a drawing tool is active: clicks go to the sketch
        self.sel_constraint: int | None = None  # the mark clicked last
        self.conflicts: set[int] = set()  # constraints shown red: what a refused constraint clashed with
        self.camera = Camera()
        self.theme: Theme = LIGHT
        self.cube_hover: str | None = None
        self._cube_press = False
        self._cube_tex: dict[str, int] = {}
        self._cube_tex_key = None
        self.cube_buttons = self._make_cube_buttons()
        self._place_cube_buttons()
        self.unit_mm = 1.0  # millimetres per display unit; the grid steps in whole display units
        self.unit = MM  # display unit for dimension labels
        self.mesh: MeshData | None = None
        self.sketch: Sketch | None = None
        self.overlay_sketches: list[Sketch] = []  # sketches on visible layers, drawn faded
        self.region_fill: list[tuple[np.ndarray, tuple]] = []  # (world triangles, RGBA) for highlighted regions
        self.sketch_sel: set[tuple[str, int]] = set()
        self.tool_sel: set[tuple[str, int]] = set()  # what a sketch tool has picked: drawn as if selected
        self.preview: list[np.ndarray] = []  # world-space polylines for rubber-banding
        self.gliding = QGuiApplication.platformName() not in ("offscreen", "minimal")  # the camera glides
        saved = saved_planes()
        self.planes_on = saved.get("model", set(datum.PLANES))  # which of the Top, Front and Right reference planes are shown
        self._planes_back = set(datum.PLANES)  # those P brings back
        self.planes_in_sketch: set[str] = saved.get("sketch", set())  # and which while sketching (none, until asked for)
        self.hover_plane: str | None = None
        self.sel_plane: str | None = None
        self._datum_half = datum.MIN_HALF
        self._plane_labels: dict[str, QLabel] = {}
        # construction plane steps ("#<step>" -> {"origin", "normal", "xdir", "label"}) and axis steps
        # ({"point", "dir", "label"}), set by the app; shown in the model view (not while sketching)
        self.construction_planes: dict[str, dict] = {}
        self.construction_axes: list[dict] = []
        self.trim_preview: list[np.ndarray] = []  # world polylines of the pieces trim would remove
        self.hover_preview: list[np.ndarray] = []  # world polylines (dashed) of what the hovered tool would add
        self.snap_mark = None  # {"kind", "at": world point, "guides": [(world a, world b)]} while drawing
        self.sel_faces: set[int] = set()
        self.sel_edges: set[int] = set()
        self.hover_face: int | None = None
        self.hover_edge: int | None = None
        self.sel_verts: set[int] = set()  # model corners (mesh.points)
        self.hover_vertex: int | None = None
        self.step_faces: set[int] = set()  # what the history step under the mouse in the panel made
        self.step_edges: set[int] = set()
        self.step_uses: dict = {}  # what that step is built from: {"lines", "points", "sketches"} (drawn green)
        self.body_looks: dict[int, dict] = {}  # body -> {"color": rgb or None, "alpha"} (see Document.body_looks)
        self.hidden_bodies: set[int] = set()  # bodies not shown or picked (the others are isolated)
        self._looks = None  # (key, colours, opaque vertex ids, see-through vertex ids) for drawing
        self.left_orbits = True  # off in a sketch, where a left drag draws and moves geometry
        self.nav = navigation.Settings()  # which mouse buttons orbit, pan and zoom (see navigation)
        self.pivot = None  # a world point orbits turn about instead of the target (set with O)
        self.cog = None  # a centre of gravity to mark (⚖ Mass), or None
        self.analysis = None  # (m, 3) RGB per triangle colouring the faces (draft or overhang), or None
        self.muted_edges: set[int] = set()  # edges picked not to be drawn
        self._quiet = None  # (key, every edge not drawn) last worked out
        self.style, self.smooth, self.mute_flat = display.load()  # how the model is drawn (see display.STYLES)
        self.capturing = False  # drawing for a saved image: no view cube, axes or pivot
        self.gpu = Buffers()  # the model on the graphics card (see gl_buffers)
        self.use_gpu = os.environ.get("RCAD_NO_GPU_BUFFERS", "") == ""  # (set it to draw the old way)
        self.materials = {}  # the project's own materials (Document.materials), set with the looks
        self.pick_map = PickMap()  # picking on the card for big models (see gpu_pick)
        self.edge_map = EdgeMap()  # (the same for their edges and corners)
        self.gpu_pick_min = MIN_TRIANGLES  # triangles from which it is used
        self._pick_gl = (None, False)  # (context, whether PyOpenGL can use it) for picking outside paintGL
        self._pick_vertex_ids = (None, None)
        self.mesh_serial = 0  # counts meshes: the buffers are made again for each new one
        self._init_touch()
        self._flat_norms = self._smooth_norms = np.zeros((0, 3), np.float32)
        self._drag_pivot = None  # what the current orbit drag turns about
        self._box_origin = None  # screen point a selection box is drawn from, while one may start
        self._double = False  # the current press is the second press of a double-click
        self.rubber = QRubberBand(QRubberBand.Rectangle, self)
        self._press = None
        self._dragged = False
        self._last = None
        self._tri = np.zeros((0, 3, 3))
        self._verts = np.zeros((0, 3), np.float32)
        self._norms = np.zeros((0, 3), np.float32)
        self._segs = np.zeros((0, 2, 3))
        self._seg_edge = np.zeros(0, int)
        self._tri_body = np.zeros(0, int)  # body of each triangle
        self._pick_tris = self._pick_segs = self._point_body = None  # what can be picked, when bodies are hidden
        self._extrude_state = None  # {"face", "center", "normal", "start_screen", "outline" | "segments", "region"?}
        # region_drag(x, y, on_arrow) -> {"center", "normal", "segments", ...} for sketch regions a left
        # drag from (x, y) would extrude, or None; set by the app
        self.region_drag = None
        self.region_arrow = None  # (center, normal): the extrude arrow on the picked sketch regions
        self._extrude_dist = 0.0
        self._fillet_state = None  # {"mids", "away", "start_screen", "radius", "kind", "dir"}
        # Value box: shows the dragged size; typing a number sets it. After the drag
        # it stays on the model (``_value_post``) so the new feature's size can be retyped.
        self.variables_source = dict  # callable returning the document's variables (mm)
        self.value_box = ValueBox(self, lambda: self.unit, lambda: self.variables_source())
        self.value_box.edited.connect(self._on_box_edited)
        self.value_box.accepted.connect(self._on_box_accepted)
        self.value_box.cancelled.connect(self._on_box_cancelled)
        self.value_box.scrubbed.connect(self._on_box_scrubbed)
        self.value_box.scrub_finished.connect(self._on_box_scrub_finished)
        # beside a dragged extrude's size: what it does to the model (picked from the drag; click to change)
        self.op_buttons = OperationButtons(self)
        self.op_buttons.chosen.connect(self.operation_chosen.emit)
        self.extrude_op = None  # the operation of the extrude whose size is in the box, or None
        self.fields = None  # FieldSet for sketch drawing tools, set by the app
        self.gimbal_source = lambda: None  # what the gimbal shows (see gimbal.py), or None
        self._gimbal_drag = None  # {"key", "start": (x, y)} while a gimbal handle is dragged
        self.paint_hooks = []  # callables run after each paint to keep overlays beside the model
        self.section = None  # the section view's cut: {"origin", "normal" (toward what is cut away)} or None
        self._section_drag = None  # (last screen point) while its arrow is dragged
        self.shortcut_handler = None  # handler(key event) -> True if it was a shortcut (set by the app)
        self.cheat_sheet = None  # the shortcut list overlay (set by the app), closed by a click
        self._value_post = None  # {"kind", "base", "dir", "value"} after a committed drag

    # -- data
    def set_mesh(self, mesh: MeshData | None):
        self.mesh = mesh
        self.mesh_serial += 1
        self._datum_half = datum.plane_half(None if mesh is None else mesh.verts)
        self.sel_faces.clear()
        self.sel_edges.clear()
        self.sel_verts.clear()
        self.hover_face = self.hover_edge = self.hover_vertex = None
        self.step_faces, self.step_edges, self.step_uses = set(), set(), {}
        if mesh is None or not len(mesh.tris):
            self._tri = np.zeros((0, 3, 3))
            self._verts = np.zeros((0, 3), np.float32)
            self._norms = np.zeros((0, 3), np.float32)
            self._segs = np.zeros((0, 2, 3))
            self._seg_edge = np.zeros(0, int)
        else:
            self._tri = mesh.verts[mesh.tris].astype(float)
            n = np.cross(self._tri[:, 1] - self._tri[:, 0], self._tri[:, 2] - self._tri[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            self._verts = np.ascontiguousarray(self._tri.reshape(-1, 3), dtype=np.float32)
            self._flat_norms = np.ascontiguousarray(np.repeat(n, 3, axis=0), dtype=np.float32)
            self._smooth_norms = display.smooth_normals(mesh.verts, mesh.tris, n, mesh.tri_face)
            self._norms = self._smooth_norms if self.smooth else self._flat_norms
            segs, owner = [], []
            for i, e in enumerate(mesh.edges):
                segs.append(np.stack([e.polyline[:-1], e.polyline[1:]], axis=1))
                owner += [i] * (len(e.polyline) - 1)
            self._segs = np.concatenate(segs) if segs else np.zeros((0, 2, 3))
            self._seg_edge = np.array(owner, int)
        self._set_bodies()
        self.update()

    # -- body looks and isolation
    def set_looks(self, looks: dict, hidden: set):
        """Body colours and see-through (Document.body_looks), and the bodies to hide (isolate)."""
        self.body_looks, self.hidden_bodies = dict(looks), set(hidden)
        self._set_bodies()
        self.update()

    def set_muted(self, edges: set):
        """The edges picked not to be drawn (Document.muted_edges)."""
        self.muted_edges, self._quiet = set(edges), None
        self.update()

    def quiet_edges(self) -> set[int]:
        """The edges not drawn: the muted ones and, when those are muted too, the flat ones."""
        key = self.mesh_serial, self.mute_flat
        if self._quiet is None or self._quiet[0] != key:
            flat = muted_lines.flat_edges(self.mesh) if self.mute_flat else set()
            self._quiet = key, self.muted_edges | flat
        return self._quiet[1]

    def _set_bodies(self):
        """Work out which triangles, edge pieces and corners can be picked (not hidden ones)."""
        m = self.mesh
        self._looks = None
        if m is None or not len(m.tris):
            self._tri_body = np.zeros(0, int)
            self._pick_tris = self._pick_segs = None
            self._point_body = None
            return
        self._tri_body = np.asarray(m.face_body, int)[m.tri_face] if len(m.face_body) else np.zeros(len(m.tris), int)
        hidden = np.array(sorted(self.hidden_bodies), int)
        # a seam (where a rod's or hole's round face closes on itself) is no edge to pick: a click in the
        # middle of a thin rod is on the rod
        seam = np.asarray(m.edge_seam, bool) if len(m.edge_seam) == len(m.edges) else np.zeros(len(m.edges), bool)
        if not len(hidden):
            self._pick_tris = None
            self._pick_segs = np.where(~seam[self._seg_edge])[0] if seam.any() and len(self._seg_edge) else None
            self._point_body = None
            return
        self._pick_tris = np.where(~np.isin(self._tri_body, hidden))[0]
        edge_body = np.asarray(m.edge_body, int) if len(m.edge_body) else np.zeros(len(m.edges), int)
        self._pick_segs = (np.where(~np.isin(edge_body[self._seg_edge], hidden) & ~seam[self._seg_edge])[0]
                           if len(self._seg_edge) else None)
        vert_body = np.zeros(len(m.verts), int)
        vert_body[m.tris.reshape(-1)] = np.repeat(self._tri_body, 3)
        self._point_body = np.array([vert_body[int(np.argmin(np.linalg.norm(m.verts - p, axis=1)))]
                                     for p in m.points], int) if len(m.points) else np.zeros(0, int)

    def body_hidden(self, body) -> bool:
        return body in self.hidden_bodies

    def _look_arrays(self):
        """(per-vertex RGBA, opaque vertex ids, see-through vertex ids), remade when the looks or the
        theme change."""
        key = (self.theme.model, id(self.mesh), repr(sorted(self.materials.items())), id(self.analysis))
        if self._looks is not None and self._looks[0] == key:
            return self._looks[1:4]
        n = len(self._tri_body)
        rgba = np.empty((n, 4), np.float32)
        rgba[:, :3], rgba[:, 3] = self.theme.model, 1.0
        mats = np.full(n, rendering.DEFAULT, object)
        for b, look in self.body_looks.items():
            on = self._tri_body == b
            _name, mat_colour, _s, _sh, mat_alpha = rendering.material(look.get("material"), self.materials)
            colour = look.get("color") if look.get("color") is not None else mat_colour
            if colour is not None:
                rgba[on, :3] = colour
            rgba[on, 3] = min(look.get("alpha", 1.0), mat_alpha)
            mats[on] = look.get("material") or rendering.DEFAULT
        if self.analysis is not None and len(self.analysis) == n:  # draft or overhang: its colours, solid
            rgba[:, :3], rgba[:, 3] = self.analysis, 1.0
        shown = ~np.isin(self._tri_body, np.array(sorted(self.hidden_bodies), int))
        clear = shown & (rgba[:, 3] < 1.0)
        ids = lambda tris: (tris[:, None] * 3 + np.arange(3)).reshape(-1).astype(np.uint32)
        colours = np.ascontiguousarray(np.repeat(rgba, 3, axis=0))
        opaque, see = ids(np.where(shown & ~clear)[0]), ids(np.where(clear)[0])
        groups = {m: (ids(np.where(shown & ~clear & (mats == m))[0]), ids(np.where(clear & (mats == m))[0]))
                  for m in sorted(set(mats.tolist()))}
        self._looks = (key, colours, opaque, see, groups)
        return colours, opaque, see

    def material_groups(self) -> dict:
        """{material: (opaque vertex ids, see-through vertex ids)} for the shown bodies."""
        self._look_arrays()
        return self._looks[4]

    def frame_all(self):
        if self.mesh is not None and len(self.mesh.verts):
            lo, hi = self.mesh.verts.min(0), self.mesh.verts.max(0)
            self.camera.target = (lo + hi) / 2.0
            self.camera.dist = max(float(np.linalg.norm(hi - lo)) * 1.8, 20.0)
        self.pivot = None
        self.update()

    def model_point(self, x, y):
        """The world point of the model under (x, y), or None."""
        if self.mesh is None or not len(self._tri):
            return None
        o, d = self.camera.ray(x, y, self.width(), self.height())
        k, t = self._ray(o, d, (x, y))
        return None if k is None else np.asarray(o, float) + t * np.asarray(d, float)

    def _wheel_point(self, x, y):
        """What zooming at (x, y) closes in on: the model there, else that spot at the target's depth."""
        hit = self.model_point(x, y)
        if hit is not None:
            return hit
        o, d = self.camera.ray(x, y, self.width(), self.height())
        on = ray_plane(o, d, self.camera.target, self.camera.back)
        return self.camera.target if on is None else on

    def _edge_tangent(self, edge_idx: int):
        """World unit direction of an edge at its middle, or None."""
        m = self.mesh
        if m is None or not (0 <= edge_idx < len(m.edges)):
            return None
        pts = np.asarray(m.edges[edge_idx].polyline, float)
        if len(pts) < 2:
            return None
        k = len(pts) // 2
        d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)] if len(pts) > 2 else pts[-1] - pts[0]
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-12 else None

    def _edge_away(self, edge_idx: int):
        """World unit vector pointing away from the material at an edge, or None."""
        m = self.mesh
        if m is None or not (0 <= edge_idx < len(m.edges)):
            return None
        return m.edge_away(edge_idx)

    # -- picking
    def pick_face(self, x, y) -> int | None:
        return self.pick_face_hit(x, y)[0]

    def pick_face_hit(self, x, y):
        """-> (face index, ray distance), or (None, None) when no model face is under the cursor."""
        if self.mesh is None or not len(self._tri):
            return None, None
        o, d = self.camera.ray(x, y, self.width(), self.height())
        k, t = self._ray(o, d, (x, y))
        return (None, None) if k is None else (int(self.mesh.tri_face[k]), t)

    def _gl_usable_now(self) -> bool:
        """_gl_usable from outside paintGL (worked out once a context)."""
        ctx = self.context()
        if ctx is None or not ctx.isValid():
            return False
        if self._pick_gl[0] is not ctx:
            self.makeCurrent()
            try:
                self._pick_gl = (ctx, self._gl_usable())
            finally:
                self.doneCurrent()
        return self._pick_gl[1]

    def pick_vertex_ids(self) -> np.ndarray:
        """The vertex ids of the triangles that can be picked (the same array while they stay the same)."""
        tris = self._pick_tris
        if self._pick_vertex_ids[0] is not tris:
            ids = (3 * np.asarray(tris, np.uint32)[:, None] + np.arange(3, dtype=np.uint32)).reshape(-1)
            self._pick_vertex_ids = (tris, np.ascontiguousarray(ids, np.uint32))
        return self._pick_vertex_ids[1]

    def _ray(self, o, d, at=None):
        """(triangle, distance) of the nearest shown triangle the ray hits, or (None, None). With a
        section on, what is cut away is passed through. `at`: the view point the ray goes through, so a
        big model can be picked on the graphics card (gpu_pick)."""
        if at is not None and self.pick_map.usable(self):
            hit = self.pick_map.ray(self, o, d, *at)
            if hit is not False:
                return hit
        keep = self._pick_tris if self._pick_tris is not None else np.arange(len(self._tri))
        if self.section is not None and len(keep):
            keep = keep[~section_view.cut_away(self.section, self._tri[keep].reshape(-1, 3)).reshape(-1, 3).all(1)]
        for _ in range(64):
            if not len(keep):
                return None, None
            k, t = ray_triangles(o, d, self._tri[keep])
            if k is None:
                return None, None
            hit = np.asarray(o, float) + t * np.asarray(d, float)
            if self.section is None or not section_view.cut_away(self.section, hit.reshape(1, 3))[0]:
                return int(keep[k]), t
            keep = np.delete(keep, k)  # its part on the cut-away side: look further along the ray
        return None, None

    def pick_edge(self, x, y, px=7.0) -> int | None:
        hit = self._edge_hit(x, y)
        return hit[0] if hit is not None and hit[1] <= px else None

    def pick_corner_or_edge(self, x, y, px=7.0) -> tuple[int | None, int | None]:
        """(corner, edge) under view point (x, y), at most one of them set. A corner wins when the
        pointer is about as close to it as to the nearest edge, so a short edge (whose corners are
        both near its middle on screen) can still be picked along its length."""
        hit = self._edge_hit(x, y)
        vertex = self.pick_vertex(x, y, px)
        if vertex is not None:
            w, h = self.width(), self.height()
            s = self.camera.project(self.mesh.points[vertex:vertex + 1], w, h)[0]
            margin = 3.0
            if hit is not None:  # at most a quarter of the edge's length on screen
                q = self.camera.project(self.mesh.edges[hit[0]].polyline, w, h)
                length = float(np.nansum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
                margin = min(margin, 0.25 * length)
            if hit is None or float(np.hypot(s[0] - x, s[1] - y)) <= hit[1] + margin:
                return vertex, None
        return None, (hit[0] if hit is not None and hit[1] <= px else None)

    def _edge_hit(self, x, y):
        """(edge, screen distance) of the edge nearest view point (x, y), or None."""
        if not len(self._segs):
            return None
        w, h = self.width(), self.height()
        keep = self._pick_segs if self._pick_segs is not None else np.arange(len(self._segs))
        if self.edge_map.usable(self):  # only the edges seen near the pointer (gpu_pick.EdgeMap)
            near = self.edge_map.near(self, x, y, EDGE_REACH)
            if near is not None:
                keep = keep[np.isin(self._seg_edge[keep], near[0])]
        if self.section is not None and len(keep):  # edges cut away by the section can't be picked
            keep = keep[~section_view.cut_away(self.section, self._segs[keep].reshape(-1, 3)).reshape(-1, 2).all(1)]
        if not len(keep):
            return None
        a = self.camera.project(self._segs[keep, 0], w, h)
        b = self.camera.project(self._segs[keep, 1], w, h)
        ok = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
        if not ok.any():
            return None
        dist = np.full(len(a), np.inf)
        dist[ok] = point_segment_dist(np.array([x, y]), a[ok], b[ok])
        if self.style == "wireframe":  # every edge shows, so every edge can be picked
            k = int(np.argmin(dist))
            return int(self._seg_edge[keep[k]]), float(dist[k])
        tried = set()
        for k in np.argsort(dist)[:24]:  # the nearest edge the model doesn't hide there
            k = int(k)
            edge = int(self._seg_edge[keep[k]])
            if not np.isfinite(dist[k]) or dist[k] > 12:
                break
            if edge in tried:
                continue
            ab = b[k] - a[k]
            t = float(np.clip(np.dot(np.array([x, y]) - a[k], ab) / max(float(ab @ ab), 1e-12), 0, 1))
            p0, p1 = self._segs[keep[k]]
            at = p0 + (p1 - p0) * t
            if self.section is not None and section_view.cut_away(self.section, at.reshape(1, 3))[0]:
                continue  # (that part of it is cut away, so not shown; another part may be)
            if self._visible(at):
                return edge, float(dist[k])
            tried.add(edge)
        return None

    def pick_vertex(self, x, y, px=7.0) -> int | None:
        """The model corner within px of view point (x, y) that the model doesn't hide, or None."""
        m = self.mesh
        if m is None or not len(m.points):
            return None
        w, h = self.width(), self.height()
        s = self.camera.project(m.points, w, h)
        d = np.linalg.norm(s - np.array([x, y]), axis=1)
        d[np.isnan(d)] = np.inf
        if self.edge_map.usable(self):  # only the corners seen near the pointer (gpu_pick.EdgeMap)
            near = self.edge_map.near(self, x, y, px + 1)
            if near is not None:
                seen = np.zeros(len(d), bool)
                seen[near[1][near[1] < len(d)]] = True
                d[~seen] = np.inf
        if self._point_body is not None:
            d[np.isin(self._point_body, np.array(sorted(self.hidden_bodies), int))] = np.inf
        if self.section is not None:  # (a corner the section cuts away isn't shown)
            d[section_view.cut_away(self.section, m.points)] = np.inf
        for k in np.argsort(d)[:4]:
            if d[k] > px:
                break
            if self._visible(m.points[k]):
                return int(k)
        return None

    def _visible(self, p) -> bool:
        """True if nothing of the model lies between the eye and world point p."""
        eye = np.asarray(self.camera.eye, float)
        to = np.asarray(p, float) - eye
        dist = float(np.linalg.norm(to))
        if dist < 1e-9 or not len(self._tri):
            return True
        at = None
        if self.pick_map.usable(self):
            s = self.camera.project(np.asarray(p, float).reshape(1, 3), self.width(), self.height())[0]
            at = None if np.isnan(s).any() else (float(s[0]), float(s[1]))
        _, t = self._ray(eye, to / dist, at)
        return t is None or t > dist - max(1e-3 * dist, 1e-4)

    def sketch_uv(self, x, y):
        if self.sketch is None:
            return None
        pl = self.sketch.plane
        o, d = self.camera.ray(x, y, self.width(), self.height())
        p = ray_plane(o, d, pl.origin, np.array(pl.normal))
        return None if p is None else pl.to_uv(p)

    def _sketch_world(self):
        pl = self.sketch.plane
        pts = np.array([pl.to3d(*p) for p in self.sketch.points]).reshape(-1, 3)
        return pl, pts

    def pick_sketch(self, x, y, px=8.0):
        """Nearest sketch entity as ('p'|'l'|'c'|'a'|'s', index); points win over lines over circles and arcs."""
        sk = self.sketch
        if sk is None or not (sk.points or sk.images):
            return None
        w, h = self.width(), self.height()
        pl, world = self._sketch_world()
        scr = self.camera.project(world, w, h)
        m = np.array([x, y])
        if sk.points:
            d = np.linalg.norm(scr - m, axis=1)
            d[np.isnan(d)] = np.inf
            if d.min() <= px:
                return ("p", int(np.argmin(d)))
        best, best_d = None, px
        for i, (a, b) in enumerate(sk.lines):
            if np.isnan(scr[a]).any() or np.isnan(scr[b]).any():
                continue
            dd = point_segment_dist(m, scr[a][None], scr[b][None])[0]
            if dd < best_d:
                best, best_d = ("l", i), dd
        for i, (c, r) in enumerate(sk.circles):
            ring = self.camera.project(np.array(self._circle_world(pl, sk.points[c], r)), w, h)
            ring = ring[~np.isnan(ring).any(1)]
            if len(ring) > 2:
                dd = point_segment_dist(m, ring[:-1], ring[1:]).min()
                if dd < best_d:
                    best, best_d = ("c", i), dd
        for kind, n, poly in (("a", len(sk.arcs), sk.arc_polyline), ("s", len(sk.splines), sk.spline_polyline),
                              ("e", len(sk.ellipses), sk.ellipse_polyline)):
            for i in range(n):
                ring = self.camera.project(np.array([pl.to3d(*q) for q in poly(i)]), w, h)
                ring = ring[~np.isnan(ring).any(1)]
                if len(ring) > 1:
                    dd = point_segment_dist(m, ring[:-1], ring[1:]).min()
                    if dd < best_d:
                        best, best_d = (kind, i), dd
        if best is None and sk.texts and (uv := self.sketch_uv(x, y)) is not None:
            for i in range(len(sk.texts)):  # anywhere over a text's letters' box
                box = sk.text_box(i)
                if box and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3]:
                    return ("t", i)
        if best is None:
            for k in range(len(sk.images)):  # a reference image by its frame (inside it is free for regions)
                frame = self.camera.project(np.array([pl.to3d(*q) for q in sk.image_corners(k)]), w, h)
                if np.isnan(frame).any():
                    continue
                ring = np.vstack([frame, frame[:1]])[:, :2]
                if point_segment_dist(m, ring[:-1], ring[1:]).min() <= px:
                    return ("i", k)
        return best

    def nearest_sketch_point(self, x, y, px=10.0) -> int | None:
        hit = self.pick_sketch(x, y, px)
        return hit[1] if hit and hit[0] == "p" else None

    @staticmethod
    def _circle_world(pl, center, r, n=64):
        t = np.linspace(0, 2 * np.pi, n + 1)
        return [pl.to3d(center[0] + r * np.cos(a), center[1] + r * np.sin(a)) for a in t]

    # -- GL
    def initializeGL(self):
        self.gpu = Buffers()  # (a new context: nothing of ours is on the card yet)
        self.pick_map = PickMap()
        self.edge_map = EdgeMap()
        ctx = self.context()
        if ctx is not None:
            ctx.aboutToBeDestroyed.connect(self._release_gpu)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)  # highlight pass redraws the same triangles at equal depth
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, 1)

    def _release_gpu(self):
        self.makeCurrent()
        self.gpu.release()
        self.pick_map.release()
        self.edge_map.release()
        self.doneCurrent()

    def _reset_gl_state(self):
        """Qt's own painting leaves texture/blend/array state behind, which tints fixed-function drawing."""
        GL.glUseProgram(0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        for cap in (GL.GL_TEXTURE_2D, GL.GL_BLEND, GL.GL_CULL_FACE, GL.GL_STENCIL_TEST, GL.GL_SCISSOR_TEST,
                    GL.GL_LINE_STIPPLE, GL.GL_ALPHA_TEST):
            GL.glDisable(cap)
        for arr in (GL.GL_COLOR_ARRAY, GL.GL_TEXTURE_COORD_ARRAY, GL.GL_NORMAL_ARRAY, GL.GL_VERTEX_ARRAY):
            GL.glDisableClientState(arr)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glBlendEquation(GL.GL_FUNC_ADD)
        GL.glDisable(GL.GL_COLOR_LOGIC_OP)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _gl_usable(self) -> bool:
        """Whether there is an OpenGL context to draw with (there isn't on a headless platform)."""
        ctx = self.context()
        if ctx is None or not ctx.isValid():
            return False
        try:  # (Qt may have a context PyOpenGL can't use, e.g. headless; ask PyOpenGL)
            from OpenGL import contextdata
            return bool(contextdata.getContext())
        except Exception:
            return False

    def paintGL(self):
        if not self._gl_usable():
            return  # (nothing to draw with: a headless test, say)
        self._reset_gl_state()
        GL.glClearColor(*self.theme.background, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        w, h = max(self.width(), 1), max(self.height(), 1)
        r = self.devicePixelRatio()
        GL.glViewport(0, 0, int(w * r), int(h * r))
        if self.style != "hidden_lines":  # (whose faces are drawn in the background's one colour)
            rendering.draw_backdrop(self, (self.theme.background_top, self.theme.background))
        view, proj = self.camera.matrices(w, h)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(proj.T.astype(np.float32))
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.3, 0.5, 1.0, 0.0))
        rendered = self.style == "rendered"
        if rendered:
            rendering.draw_backdrop(self)
        GL.glLoadMatrixf(view.T.astype(np.float32))

        if not rendered:
            self._draw_grid()
        self._draw_model()
        if not rendered or self.sketch is not None:  # (a rendered model alone: no planes or sketches)
            self._draw_planes()
        self._draw_extrude_preview()
        self._draw_hover_preview()
        self._draw_region_arrow()
        gimbal.draw(self)
        self._draw_sketch()
        self._draw_step_uses()
        section_view.draw_plane(self)
        if self.capturing:  # a saved image: the model only
            return
        self._draw_origin()
        self._draw_pivot()
        self._draw_cog()
        self._draw_cube()

    def _grid_step(self):
        return self.unit_mm * 10.0 ** np.floor(np.log10(self.camera.dist / 4 / self.unit_mm))

    def _draw_grid(self):
        GL.glDisable(GL.GL_LIGHTING)
        step = self._grid_step()
        n = 10
        pl = self.sketch.plane if self.sketch else None
        key = (float(step), None if pl is None else (tuple(pl.origin), tuple(pl.xdir), tuple(pl.normal)))
        if getattr(self, "_grid", (None,))[0] != key:  # (made again only when the step or plane changes)
            k = np.arange(-n, n + 1) * step
            ends = np.concatenate([np.stack([np.c_[k, np.full_like(k, -n * step)], np.c_[k, np.full_like(k, n * step)]], 1),
                                   np.stack([np.c_[np.full_like(k, -n * step), k], np.c_[np.full_like(k, n * step), k]], 1)])
            uv = ends.reshape(-1, 2)
            pts = plane_points(pl, uv) if pl is not None else np.c_[uv, np.zeros(len(uv))]
            self._grid = (key, list(pts.reshape(-1, 2, 3)))
        gpu = self.gpu if self.use_gpu and self.gpu.ready() else None
        GL.glLineWidth(1)
        lines = self._grid[1]
        draw_strips(gpu, lines, [tuple(self.theme.grid)] * len(lines), GL.GL_LINES)
        GL.glLineWidth(2)
        ext = step * n
        axes = [np.array([(0, 0, 0), vec], float) for vec in ((ext, 0, 0), (0, ext, 0), (0, 0, ext))]
        draw_strips(gpu, axes, [(0.85, 0.2, 0.2), (0.2, 0.7, 0.2), (0.2, 0.3, 0.9)], GL.GL_LINES)
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_LIGHTING)

    def _tri_range(self, face):
        tf = self.mesh.tri_face
        return int(np.searchsorted(tf, face, "left")), int(np.searchsorted(tf, face, "right"))

    def set_display(self, style: str | None = None, smooth: bool | None = None, mute_flat: bool | None = None):
        """Draw the model in another style (display.STYLES) or with smooth or flat shading."""
        if style is not None:
            if style not in display.STYLES:
                raise ValueError(f"no display style {style!r}")
            self.style = style
        if smooth is not None:
            self.smooth = bool(smooth)
            self._norms = self._smooth_norms if self.smooth else self._flat_norms
        if mute_flat is not None:
            self.mute_flat = bool(mute_flat)
        self.update()

    def _draw_model(self):
        if not len(self._verts):
            return
        style = self.style
        gpu = self.gpu.sync(self) if self.use_gpu else False
        colours, opaque, see = self._look_arrays()

        def bind(with_colours: bool = False):
            if gpu:
                self.gpu.bind_mesh(colours if with_colours else None)
                return
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._verts)
            GL.glNormalPointer(GL.GL_FLOAT, 0, self._norms)
            if with_colours:
                GL.glEnableClientState(GL.GL_COLOR_ARRAY)
                GL.glColorPointer(4, GL.GL_FLOAT, 0, colours)

        def draw(ids):
            if not len(ids):
                return
            if gpu:
                self.gpu.draw_ids(ids)
            else:
                GL.glDrawElements(GL.GL_TRIANGLES, len(ids), GL.GL_UNSIGNED_INT, ids)

        def unbind():
            if gpu:
                self.gpu.unbind()
            else:
                for c in (GL.GL_COLOR_ARRAY, GL.GL_NORMAL_ARRAY, GL.GL_VERTEX_ARRAY):
                    GL.glDisableClientState(c)

        def lit(on: bool, lights: int = 1):
            if gpu:
                self.gpu.lit(on, lights)

        section_view.clip_on(self)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        lights = len(rendering.LIGHTS) if style == "rendered" else 1
        if style == "hidden_lines":  # faces in the background colour: they only hide what is behind
            everything = np.concatenate([opaque, see]).astype(np.uint32) if len(see) else opaque
            see = np.zeros(0, np.uint32)
            bind()
            GL.glDisable(GL.GL_LIGHTING)
            GL.glColor3f(*self.theme.background)
            draw(everything)
            GL.glEnable(GL.GL_LIGHTING)
        elif style == "wireframe":
            see = np.zeros(0, np.uint32)
            bind()
        elif style == "rendered":  # three lights, each material's highlights, and a shadow on the ground
            rendering.lights_on()
            bind()
            rendering.draw_shadow(self, opaque, draw if gpu else None)
            bind(True)
            lit(True, lights)
            rendering.draw_bodies(self, colours, self.material_groups(), see_through=False, draw=draw)
            lit(False)
            if gpu:
                self.gpu.colours_off()
            else:
                GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        else:
            bind(True)
            lit(True)
            draw(opaque)
            lit(False)
            if gpu:
                self.gpu.colours_off()
            else:
                GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        hidden = np.isin(self.mesh.face_body, sorted(self.hidden_bodies)) if self.hidden_bodies else None
        lit(style != "hidden_lines" and style != "wireframe", lights)
        for faces, col in ((self.step_faces | ({self.hover_face} - {None}), self.theme.face_hover),
                           (self.sel_faces, self.theme.face_select)):
            GL.glColor3f(*col)
            for f in faces:
                if hidden is not None and f < len(hidden) and hidden[f]:
                    continue
                a, b = self._tri_range(f)
                GL.glDrawArrays(GL.GL_TRIANGLES, a * 3, (b - a) * 3)
        lit(False)
        unbind()
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

        GL.glDisable(GL.GL_LIGHTING)
        t = self.theme
        hidden_edges = ({i for i, b in enumerate(self.mesh.edge_body) if b in self.hidden_bodies}
                        if self.hidden_bodies else set())

        def lines(which=None):
            """All the shown edges (but the muted ones), or just edges `which`, in the current colour and width."""
            if gpu:
                self.gpu.draw_edges(self, which)
                return
            for i in (range(len(self.mesh.edges)) if which is None else which):
                if i in hidden_edges or (which is None and i in self.quiet_edges()):
                    continue
                GL.glBegin(GL.GL_LINE_STRIP)
                for p in self.mesh.edges[i].polyline:
                    GL.glVertex3f(*p)
                GL.glEnd()

        if style == "hidden_lines":  # the edges behind faces, dashed and faint
            GL.glDepthFunc(GL.GL_GREATER)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glEnable(GL.GL_LINE_STIPPLE)
            GL.glLineStipple(2, 0x0F0F)
            GL.glLineWidth(1)
            GL.glColor3f(*(0.55 * np.asarray(t.edge) + 0.45 * np.asarray(t.background)))
            lines()
            GL.glDisable(GL.GL_LINE_STIPPLE)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDepthFunc(GL.GL_LEQUAL)
        if style == "wireframe":
            GL.glDisable(GL.GL_DEPTH_TEST)
        n_edges = len(self.mesh.edges)
        picked = {i for i in self.sel_edges if 0 <= i < n_edges and i not in hidden_edges}
        hovered = ({i for i in self.step_edges | ({self.hover_edge} - {None}) if 0 <= i < n_edges}
                   - hidden_edges - picked)
        if style not in ("shaded", "rendered"):  # every edge, then the picked and hovered ones over them
            GL.glLineWidth(1.5)
            GL.glColor3f(*t.edge)
            lines()
        GL.glLineWidth(3)
        if hovered:
            GL.glColor3f(*t.edge_hover)
            lines(sorted(hovered))
        if picked:
            GL.glColor3f(*t.edge_select)
            lines(sorted(picked))
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        if len(see):  # see-through bodies last, over everything else, without hiding what's behind
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
            GL.glDepthMask(GL.GL_FALSE)
            bind(True)
            lit(True, lights)
            if style == "rendered":
                rendering.draw_bodies(self, colours, self.material_groups(), see_through=True, draw=draw)
            else:
                draw(see)
            lit(False)
            unbind()
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
        if style == "rendered":
            rendering.lights_off()
        section_view.clip_off()
        section_view.draw_caps(self, colours)
        GL.glDisable(GL.GL_LIGHTING)
        self._draw_corners()
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_step_uses(self):
        """What the history step under the pointer is built from (its picked faces, edges, corners
        and bodies, its sketches, planes and axes), dashed on top: a fillet's edges are gone from
        the finished model, and a face can be hidden behind the rest."""
        u = self.step_uses
        if not u or self.sketch is not None:
            return
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        for sk in u.get("sketches", ()):
            self._draw_sketch_geometry(sk, set(), self.theme.uses)
        GL.glColor3f(*self.theme.uses)
        GL.glEnable(GL.GL_LINE_STIPPLE)
        GL.glLineStipple(1, 0x3F3F)
        GL.glLineWidth(2.5)
        for poly in u.get("lines", ()):
            GL.glBegin(GL.GL_LINE_STRIP)
            for p in poly:
                GL.glVertex3f(*p)
            GL.glEnd()
        GL.glDisable(GL.GL_LINE_STIPPLE)
        GL.glLineWidth(1)
        if u.get("points"):
            GL.glEnable(GL.GL_POINT_SMOOTH)
            GL.glPointSize(9)
            GL.glBegin(GL.GL_POINTS)
            for p in u["points"]:
                GL.glVertex3f(*p)
            GL.glEnd()
            GL.glPointSize(1)
            GL.glDisable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_corners(self):
        """The hovered and selected model corners, as round dots on top."""
        m, t = self.mesh, self.theme
        dots = [(k, t.edge_select, 9) for k in sorted(self.sel_verts) if 0 <= k < len(m.points)]
        if self.hover_vertex is not None and self.hover_vertex not in self.sel_verts and self.hover_vertex < len(m.points):
            dots.append((self.hover_vertex, t.edge_hover, 8))
        if not dots:
            return
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        for k, col, size in dots:
            GL.glPointSize(size)
            GL.glColor3f(*col)
            GL.glBegin(GL.GL_POINTS)
            GL.glVertex3f(*m.points[k])
            GL.glEnd()
        GL.glPointSize(1)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_cog(self):
        """The centre of gravity (⚖ Mass), as the usual circle in black and white quarters, on top."""
        if self.cog is None:
            return
        o = np.asarray(self.cog, float)
        s = 1.0 / self._px_per_world(o)
        r, u = self.camera.right * s, self.camera.up * s
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        radius = 9.0
        for q in range(4):
            GL.glColor3f(*((0.05, 0.05, 0.05) if q % 2 == 0 else (0.97, 0.97, 0.97)))
            GL.glBegin(GL.GL_TRIANGLE_FAN)
            GL.glVertex3f(*o)
            for a in np.linspace(q * np.pi / 2, (q + 1) * np.pi / 2, 9):
                GL.glVertex3f(*(o + radius * (np.cos(a) * r + np.sin(a) * u)))
            GL.glEnd()
        GL.glColor3f(0.05, 0.05, 0.05)
        GL.glLineWidth(1.5)
        GL.glBegin(GL.GL_LINE_LOOP)
        for a in np.linspace(0, 2 * np.pi, 36, endpoint=False):
            GL.glVertex3f(*(o + radius * (np.cos(a) * r + np.sin(a) * u)))
        GL.glEnd()
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_pivot(self):
        """The set orbit centre (or the one the current drag turns about), as a ringed dot on top."""
        p = self.pivot if self.pivot is not None else self._drag_pivot
        if p is None:
            return
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        for size, col in ((13, (1.0, 1.0, 1.0)), (9, (0.95, 0.5, 0.1))):
            GL.glPointSize(size)
            GL.glColor3f(*col)
            GL.glBegin(GL.GL_POINTS)
            GL.glVertex3f(*map(float, p))
            GL.glEnd()
        GL.glPointSize(1)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _face_outline(self, face_idx):
        """Boundary edges of a face as (vertex_a, vertex_b) pairs of global vertex indices."""
        m = self.mesh
        if m is None or not len(m.tris) or not (0 <= face_idx < len(m.tri_face)):
            return []
        tf, tris = m.tri_face, m.tris
        count: dict[tuple[int, int], int] = {}
        for i in np.where(tf == face_idx)[0]:
            a, b, c = tris[i]
            for e in ((a, b), (b, c), (c, a)):
                k = (min(e), max(e))
                count[k] = count.get(k, 0) + 1
        return [(u, v) for (u, v), n in count.items() if n == 1]

    def _curved_drag(self, face, x, y):
        """The drag state for pushing or pulling curved face `face` from (x, y), or None: the arrow
        starts where the pointer is on the face, along the face's normal there, and the outline
        shows the face moved out along its own normal at every point."""
        m = self.mesh
        if m is None or not 0 <= face < len(m._face_shapes):
            return None
        shape = m._face_shapes[face]
        hit = self.model_point(x, y)
        if hit is None:
            return None
        try:
            n = np.asarray(tuple(shape.normal_at(Vector(*map(float, hit)))), float)
        except Exception:
            return None
        if np.linalg.norm(n) < 1e-9:
            return None
        outline = self._face_outline(face)
        normals = {}
        for a, b in outline:
            for v in (a, b):
                if v not in normals:
                    try:
                        normals[v] = np.asarray(tuple(shape.normal_at(Vector(*map(float, m.verts[v])))), float)
                    except Exception:
                        normals[v] = n
        return {"face": face, "center": np.asarray(hit, float), "normal": n / np.linalg.norm(n),
                "start_screen": (x, y), "outline": outline, "curved": normals}

    def _draw_hover_preview(self):
        """The edges the tool under the pointer would add, dashed and seen through the model."""
        if not self.hover_preview:
            return
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LINE_STIPPLE)
        GL.glLineStipple(2, 0x0F0F)
        GL.glLineWidth(2)
        GL.glColor3f(*self.theme.preview)
        for poly in self.hover_preview:
            GL.glBegin(GL.GL_LINE_STRIP)
            for p in poly:
                GL.glVertex3f(*p)
            GL.glEnd()
        GL.glLineWidth(1)
        GL.glDisable(GL.GL_LINE_STIPPLE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_extrude_preview(self):
        """Draw the drag-to-extrude preview: offset face outline + drag axis."""
        st = self._extrude_state
        if st is None or (self.mesh is None and "segments" not in st):
            return
        c, n = st["center"], st["normal"]
        d = self._extrude_dist
        if abs(d) < 1e-6:
            return
        GL.glDisable(GL.GL_LIGHTING)
        t = self.theme
        # 1. Drag axis: thick line from face center to offset position
        end = c + d * n
        GL.glLineWidth(3)
        GL.glColor3f(*t.model)
        GL.glBegin(GL.GL_LINES)
        GL.glVertex3f(*c)
        GL.glVertex3f(*end)
        GL.glEnd()
        # 2. Arrowhead (small V at the tip)
        up = np.array([0, 1, 0], float)
        side = np.cross(n, up)
        if np.linalg.norm(side) < 1e-9:
            side = np.array([1, 0, 0], float)
        side /= np.linalg.norm(side)
        L = 0.15 * max(1.0, abs(d))
        b1 = end - L * n + side * L * 0.5
        b2 = end - L * n - side * L * 0.5
        GL.glLineWidth(2)
        GL.glBegin(GL.GL_LINES)
        GL.glVertex3f(*b1)
        GL.glVertex3f(*end)
        GL.glVertex3f(*b2)
        GL.glEnd()
        # 3. Offset silhouette of the selected face (outline of the extruded top)
        if "segments" in st:
            segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in st["segments"]]
        else:
            verts = self.mesh.verts
            segs = [(np.asarray(verts[a], float), np.asarray(verts[b], float)) for a, b in st["outline"]]
        GL.glLineWidth(2)
        GL.glColor3f(0.0, 0.9, 0.6)  # teal for preview
        GL.glBegin(GL.GL_LINES)
        bent = st.get("curved")
        if bent is not None:  # each point of a curved face moves along the face's own normal there
            segs = [(np.asarray(verts[a], float) + d * bent[a] - d * n, np.asarray(verts[b], float) + d * bent[b] - d * n)
                    for a, b in st["outline"]]
        for pa, pb in segs:
            GL.glVertex3f(*(pa + d * n))
            GL.glVertex3f(*(pb + d * n))
        for pa in st.get("corners", []):  # a region grows a whole new body: show its sides too
            pa = np.asarray(pa, float)
            GL.glVertex3f(*pa)
            GL.glVertex3f(*(pa + d * n))
        GL.glEnd()
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_LIGHTING)

    # -- origin and reference planes
    @property
    def show_planes(self) -> bool:
        """Whether any reference plane is shown."""
        return bool(self.planes_on)

    def plane_keys(self) -> list[str]:
        """The planes on show: the reference planes (unless hidden) and, but not in a sketch, the
        construction planes."""
        shown = [k for k in datum.PLANES if k in self.shown_planes()]
        return shown if self.sketch is not None else shown + list(self.construction_planes)

    def shown_planes(self) -> set[str]:
        """The reference planes shown now: a sketch has its own choice of them."""
        return self.planes_in_sketch if self.sketch is not None else self.planes_on

    def plane_frame(self, key: str) -> tuple:
        """(centre, normal, right, up, half side) of a reference or construction plane."""
        if key in datum.PLANES:
            n, u, v = datum.axes(key)
            return np.zeros(3), n, u, v, self._datum_half
        c = self.construction_planes[key]
        n, u = np.asarray(c["normal"], float), np.asarray(c["xdir"], float)
        return np.asarray(c["origin"], float), n, u, np.cross(n, u), self._datum_half * 0.6

    def _corners(self, key: str) -> np.ndarray:
        o, _, u, v, half = self.plane_frame(key)
        return o + np.array([(-u - v), (u - v), (u + v), (-u + v)]) * half

    def plane_name(self, key: str) -> str:
        return key if key in datum.PLANES else self.construction_planes[key]["label"]

    def pick_plane(self, x, y) -> str | None:
        """The plane under view point (x, y) (a reference plane's name or a construction plane's
        "#<step>"), or None (also while they are hidden, or in a sketch)."""
        if self.sketch is not None:
            return None
        o, d = self.camera.ray(x, y, self.width(), self.height())
        o, d = np.asarray(o, float), np.asarray(d, float)
        best = None
        for key in self.plane_keys():
            c, n, u, v, half = self.plane_frame(key)
            den = float(n @ d)
            if abs(den) < 1e-9:
                continue  # the ray runs along the plane
            t = float(n @ (c - o)) / den
            if t <= 0:
                continue
            p = o + t * d - c
            if abs(float(p @ u)) <= half and abs(float(p @ v)) <= half and (best is None or t < best[1]):
                best = (key, t)
        return None if best is None else best[0]

    def toggle_planes(self):
        """P: hide the reference planes, or show again those that were (all, if they were hidden one by one).
        In a sketch: show them all there, or none."""
        if self.sketch is not None:
            self.planes_in_sketch = set() if self.planes_in_sketch else set(datum.PLANES)
            self._keep_planes()
            self.planes_toggled.emit(bool(self.planes_in_sketch))
            self.update()
            return
        if self.planes_on:
            self._planes_back = set(self.planes_on)
            self._set_planes(set())
        else:
            self._set_planes(self._planes_back or set(datum.PLANES))
        self.planes_toggled.emit(self.show_planes)

    def show_plane(self, name: str, on: bool):
        """Show or hide one reference plane (in a sketch: only while sketching)."""
        if self.sketch is not None:
            self.planes_in_sketch = self.planes_in_sketch | {name} if on else self.planes_in_sketch - {name}
            self._keep_planes()
            self.update()
            return
        self._set_planes(self.planes_on | {name} if on else self.planes_on - {name})
        self._planes_back = set(self.planes_on)

    def _set_planes(self, names: set):
        self.planes_on = set(names)
        for attr in ("hover_plane", "sel_plane"):
            if getattr(self, attr) in datum.PLANES and getattr(self, attr) not in self.planes_on:
                setattr(self, attr, None)
        self._keep_planes()
        self.update()

    def _keep_planes(self):
        """The planes shown are remembered between runs."""
        for where, names in (("model", self.planes_on), ("sketch", self.planes_in_sketch)):
            QSettings("rcad", "rcad").setValue(f"planes/{where}", ",".join(k for k in datum.PLANES if k in names) or "none")

    def _draw_planes(self):
        """Translucent squares with thin outlines. The model hides what is behind it; the planes
        do not hide each other."""
        self._draw_axes()
        keys = self.plane_keys()
        if not keys:
            return
        t = self.theme
        quiet = self.mesh is not None and len(self.mesh.verts) > 0  # there is a part to look at: planes step back
        edge = tuple(0.4 * np.asarray(t.datum_edge) + 0.6 * np.asarray(t.background)) if quiet else tuple(t.datum_edge)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(2.0, 4.0)  # a model face lying on a plane stays on top of it (the model's is 1, 1)
        for name in keys:
            alpha = 0.2 if name == self.sel_plane else 0.14 if name == self.hover_plane else 0.025 if quiet else 0.07
            GL.glColor4f(*t.datum_fill, alpha)
            GL.glBegin(GL.GL_QUADS)
            for p in self._corners(name):
                GL.glVertex3f(*p)
            GL.glEnd()
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        gpu = self.gpu if self.use_gpu and self.gpu.ready() else None
        loop = lambda name: np.vstack([np.asarray(self._corners(name), float), np.asarray(self._corners(name), float)[:1]])
        rest = [name for name in keys if name != self.sel_plane]
        GL.glLineWidth(1)
        draw_strips(gpu, [loop(name) for name in rest],
                    [tuple(t.datum_hover) if name == self.hover_plane else edge for name in rest])
        if self.sel_plane in keys:
            GL.glLineWidth(2)
            draw_strips(gpu, [loop(self.sel_plane)], [tuple(t.face_select)])
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_axes(self):
        """Construction axes: long dash-dot lines, never hidden by the model."""
        if self.sketch is not None or not self.construction_axes:
            return
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LINE_STIPPLE)
        GL.glLineStipple(2, 0x27FF)
        GL.glLineWidth(1.5)
        GL.glColor3f(*self.theme.datum_edge)
        half = self._datum_half * 0.8
        GL.glBegin(GL.GL_LINES)
        for a in self.construction_axes:
            p, d = np.asarray(a["point"], float), np.asarray(a["dir"], float)
            GL.glVertex3f(*(p - d * half))
            GL.glVertex3f(*(p + d * half))
        GL.glEnd()
        GL.glLineWidth(1)
        GL.glDisable(GL.GL_LINE_STIPPLE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_origin(self):
        """A dot in a thin ring at (0, 0, 0), the same size on screen at any zoom, never hidden."""
        o = np.zeros(3)
        s = 1.0 / self._px_per_world(o)
        r, u = self.camera.right * s, self.camera.up * s
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glEnable(GL.GL_POLYGON_SMOOTH)
        GL.glColor3f(*self.theme.origin)
        GL.glBegin(GL.GL_TRIANGLE_FAN)  # the dot: 2.5 px radius
        GL.glVertex3f(*o)
        for a in np.linspace(0, 2 * np.pi, 21):
            GL.glVertex3f(*(o + 2.5 * (np.cos(a) * r + np.sin(a) * u)))
        GL.glEnd()
        GL.glLineWidth(1.2)
        GL.glBegin(GL.GL_LINE_LOOP)  # the ring: 7 px radius
        for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
            GL.glVertex3f(*(o + 7.0 * (np.cos(a) * r + np.sin(a) * u)))
        GL.glEnd()
        GL.glLineWidth(1)
        GL.glDisable(GL.GL_POLYGON_SMOOTH)
        GL.glDisable(GL.GL_LINE_SMOOTH)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _sync_plane_labels(self):
        """Each plane's name inside its top-left corner; hidden when the plane is seen edge-on."""
        w, h = self.width(), self.height()
        keys = self.plane_keys() if self.style != "rendered" or self.sketch is not None else []
        for name in list(self._plane_labels):
            if name not in keys and name not in datum.PLANES:  # a construction plane that is gone
                self._plane_labels.pop(name).deleteLater()
        for name in list(datum.PLANES) + [k for k in keys if k not in datum.PLANES]:
            lbl = self._plane_labels.get(name)
            if lbl is None:
                lbl = self._plane_labels[name] = QLabel(name, self)
                lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
            if name not in keys:
                lbl.hide()
                continue
            lbl.setText(self.plane_name(name))
            c, n, u, v, half = self.plane_frame(name)
            facing = abs(float(n @ self.camera.back))
            anchor = c + (-u + v) * half + (u - v) * half * 0.05
            s = self.camera.project(anchor.reshape(1, 3), w, h)[0]
            if facing < 0.2 or np.isnan(s).any():
                lbl.hide()
                continue
            lit = name in (self.sel_plane, self.hover_plane)
            weight = 600 if lit else 400
            color = "rgba({}, {}, {}, {})".format(*(int(c * 255) for c in self.theme.datum_text), 255 if lit else 140)
            lbl.setStyleSheet(f"color: {color}; background: transparent; font-family: sans-serif;"
                              f" font-size: 11px; font-weight: {weight};")
            lbl.adjustSize()
            lbl.move(int(s[0]), int(s[1]))
            lbl.show()
            lbl.lower()  # under value boxes, quick buttons and other overlays

    def gimbal_spec(self):
        try:
            return self.gimbal_source()
        except Exception:
            return None

    def _px_per_world(self, point) -> float:
        depth = max(1e-6, abs(float(np.dot(np.asarray(point, float) - self.camera.eye, self.camera.back))))
        return self.height() / (2.0 * depth * FOV_TAN)

    ARROW_PX = 72  # length of the region extrude arrow on screen

    def _arrow_ends(self):
        """World base and tip of the region extrude arrow, or None while it is hidden."""
        if self.region_arrow is None or self._extrude_state is not None or self.sketch is not None:
            return None
        c, n = (np.asarray(v, float) for v in self.region_arrow)
        return c, c + n * (self.ARROW_PX / self._px_per_world(c))

    def on_region_arrow(self, x, y, px=8.0) -> bool:
        ends = self._arrow_ends()
        if ends is None:
            return False
        a, b = self.camera.project(np.array(ends), self.width(), self.height())
        if np.isnan(a).any() or np.isnan(b).any():
            return False
        ab, ap = b - a, np.array([x, y], float) - a
        t = float(np.clip(ap @ ab / max(ab @ ab, 1e-9), 0, 1))
        return float(np.linalg.norm(ap - t * ab)) <= px

    def _draw_region_arrow(self):
        ends = self._arrow_ends()
        if ends is None:
            return
        base, tip = ends
        n = tip - base
        length = float(np.linalg.norm(n))
        n = n / length
        side = np.cross(n, self.camera.back)
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(n, self.camera.up)
        side /= np.linalg.norm(side)
        head = 0.28 * length
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)  # stays visible on top of the region it rises from
        GL.glColor3f(1.0, 0.55, 0.15)
        GL.glLineWidth(4)
        GL.glBegin(GL.GL_LINES)
        GL.glVertex3f(*base)
        GL.glVertex3f(*(tip - n * head * 0.5))
        GL.glEnd()
        GL.glBegin(GL.GL_TRIANGLES)
        GL.glVertex3f(*tip)
        GL.glVertex3f(*(tip - n * head + side * head * 0.45))
        GL.glVertex3f(*(tip - n * head - side * head * 0.45))
        GL.glEnd()
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_sketch_geometry(self, sk: Sketch, selected: set, base_color):
        """A sketch's curves and points, gathered into a few arrays and drawn a batch at a time (solid
        curves, dashed construction curves, points), each in its colour."""
        pl = sk.plane
        world = plane_points(pl, sk.points) if len(sk.points) else np.zeros((0, 3))

        focus = next((c for c in (self.dim_hover, self.dim_active, self.sel_constraint) if c is not None), None)
        measured = self.dim_items(focus) if sk is self.sketch else set()
        measured_color = self.lit_color()
        projected = sk.projected_items()
        select, faded = tuple(self.theme.sketch_select), tuple(base_color)

        def col(kind, i):
            if (kind, i) in measured:
                return tuple(measured_color)  # in the label's colour: what it measures or holds
            if (kind, i) in selected:
                return select
            return tuple(self.PROJECTED) if (kind, i) in projected else faded  # projected model edges in their own colour

        solid, dashed = ([], []), ([], [])

        def stroke(kind, i, pts):
            group = dashed if sk.is_construction(kind, i) else solid  # construction: thin and dashed
            group[0].append(pts)
            group[1].append(col(kind, i))

        for i, (a, b) in enumerate(sk.lines):
            stroke("l", i, world[[a, b]])
        t = np.linspace(0, 2 * np.pi, 65)
        ring = np.c_[np.cos(t), np.sin(t)]
        for i, (c, r) in enumerate(sk.circles):
            stroke("c", i, plane_points(pl, np.asarray(sk.points[c], float) + r * ring))
        for i in range(len(sk.arcs)):
            stroke("a", i, plane_points(pl, sk.arc_polyline(i)))
        for i in range(len(sk.splines)):
            stroke("s", i, plane_points(pl, sk.spline_polyline(i)))
        for i in range(len(sk.ellipses)):
            stroke("e", i, plane_points(pl, sk.ellipse_polyline(i)))
        for i in range(len(sk.texts)):
            for poly in sk.text_polylines(i):
                stroke("t", i, plane_points(pl, poly))
        gpu = self.gpu if self.use_gpu and self.gpu.ready() else None
        GL.glLineWidth(2.5)
        draw_strips(gpu, *solid)
        if dashed[0]:
            GL.glLineWidth(1.5)
            GL.glEnable(GL.GL_LINE_STIPPLE)
            GL.glLineStipple(3, 0x5555)
            draw_strips(gpu, *dashed)
            GL.glDisable(GL.GL_LINE_STIPPLE)
        if sk is self.sketch and sk.ellipses:  # while editing: each ellipse's axes, faint and dashed
            GL.glLineWidth(1)
            GL.glEnable(GL.GL_LINE_STIPPLE)
            GL.glLineStipple(2, 0x3333)
            axes = [world[[c, end]] for c, a, b, *_ in sk.ellipses for end in (a, b)]
            draw_strips(gpu, axes, [tuple(0.5 * np.asarray(base_color) + 0.5 * np.asarray(self.theme.background))]
                        * len(axes))
            GL.glDisable(GL.GL_LINE_STIPPLE)
        GL.glLineWidth(2.5)
        GL.glPointSize(8)
        if len(world):
            draw_strips(gpu, [world], [col("p", i) for i in range(len(world))], GL.GL_POINTS)

    def _draw_sketch(self):
        sk = self.sketch
        if sk is None and not self.preview and not self.overlay_sketches and not self.region_fill:
            return
        if sk is None and self.style == "rendered" and not self.preview and not self.region_fill:
            return
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        for other in self.overlay_sketches:  # pictures to trace over, under everything drawn in the sketch
            if other is not sk and other.images:
                reference_images_gl.draw(self, other, set(), faded=True)
        if sk is not None and sk.images:
            reference_images_gl.draw(self, sk, self.sketch_sel)
        if self.region_fill:
            GL.glEnable(GL.GL_BLEND)
            # keep framebuffer alpha at 1: Qt composites this widget as premultiplied alpha
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
            for tris, color in self.region_fill:
                GL.glColor4f(*color)
                GL.glBegin(GL.GL_TRIANGLES)
                for p in tris.reshape(-1, 3):
                    GL.glVertex3f(*p)
                GL.glEnd()
            GL.glDisable(GL.GL_BLEND)
        for other in self.overlay_sketches:
            if other is not sk:
                self._draw_sketch_geometry(other, set(), self.theme.sketch_faded)
        if sk is not None:
            self._draw_sketch_geometry(sk, self.sketch_sel | self.tool_sel, self.theme.sketch)
        if sk is not None and self.snap_mark is not None:
            self._draw_snap_mark(self.snap_mark)
        gpu = self.gpu if self.use_gpu and self.gpu.ready() else None
        if sk is not None and self.trim_preview:
            GL.glLineWidth(4)
            polys = [np.asarray(p, float).reshape(-1, 3) for p in self.trim_preview]
            draw_strips(gpu, polys, [self.REMOVED] * len(polys))
        if self.preview:
            GL.glLineWidth(1.5)
            polys = [np.asarray(p, float).reshape(-1, 3) for p in self.preview]
            draw_strips(gpu, polys, [tuple(self.theme.preview)] * len(polys))
        GL.glLineWidth(1)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    SNAP_COLOR = (0.15, 0.75, 0.95)

    def _draw_snap_mark(self, mark):
        """A small screen-sized symbol at the snap point (square: point, triangle: midpoint, cross: on a
        curve) and dashed alignment guides."""
        at = np.asarray(mark["at"], float)
        s = 6.0 / self._px_per_world(at)  # half size: 6 px
        r, u = self.camera.right * s, self.camera.up * s
        GL.glColor3f(*self.SNAP_COLOR)
        GL.glLineWidth(1.5)
        if mark["guides"]:
            GL.glEnable(GL.GL_LINE_STIPPLE)
            GL.glLineStipple(2, 0x3333)
            GL.glBegin(GL.GL_LINES)
            for a, b in mark["guides"]:
                GL.glVertex3f(*a)
                GL.glVertex3f(*b)
            GL.glEnd()
            GL.glDisable(GL.GL_LINE_STIPPLE)
        kind = mark["kind"]
        if kind == "point":
            shape = [at - r - u, at + r - u, at + r + u, at - r + u]
        elif kind == "midpoint":
            shape = [at - r - u, at + r - u, at + u * 1.1]
        elif kind in ("on_line", "on_circle"):
            shape = None
            GL.glBegin(GL.GL_LINES)
            for p in (at - r - u, at + r + u, at - r + u, at + r - u):
                GL.glVertex3f(*p)
            GL.glEnd()
        else:  # alignment only: a small dot-like diamond
            shape = [at - r * 0.6, at - u * 0.6, at + r * 0.6, at + u * 0.6]
        if shape is not None:
            GL.glBegin(GL.GL_LINE_LOOP)
            for p in shape:
                GL.glVertex3f(*p)
            GL.glEnd()
        GL.glLineWidth(1)

    # -- orientation cube
    def _cube_rect(self):
        return viewcube.rect(self.width())

    def _draw_cube(self):
        w, h, ratio = self.width(), self.height(), self.devicePixelRatio()
        x, y, s = self._cube_rect()
        rot = viewcube.rotation(self.camera)
        t = self.theme
        GL.glViewport(int(x * ratio), int((h - y - s) * ratio), int(s * ratio), int(s * ratio))
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glOrtho(-viewcube.EXTENT, viewcube.EXTENT, -viewcube.EXTENT, viewcube.EXTENT, -10, 10)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        m = np.eye(4)
        m[:3, :3] = rot
        GL.glLoadMatrixf(m.T.astype(np.float32))
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        for name, (_, _, corners) in viewcube.FACES.items():
            GL.glColor3f(*(t.cube_hover if name == self.cube_hover else t.cube_face))
            GL.glBegin(GL.GL_QUADS)
            for c in corners:
                GL.glVertex3f(*c)
            GL.glEnd()
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glColor3f(*t.cube_edge)
        GL.glLineWidth(1.5)
        for _, _, corners in viewcube.FACES.values():
            GL.glBegin(GL.GL_LINE_LOOP)
            for c in corners:
                GL.glVertex3f(*c)
            GL.glEnd()
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        GL.glPointSize(8 * ratio)
        GL.glBegin(GL.GL_POINTS)
        for name in viewcube.visible_corners(rot):
            GL.glColor3f(*(t.cube_hover if name == self.cube_hover else t.cube_edge))
            GL.glVertex3f(*(np.asarray(viewcube.CORNERS[name], float) * 1.025))
        GL.glEnd()
        GL.glDisable(GL.GL_POINT_SMOOTH)
        GL.glDisable(GL.GL_BLEND)
        GL.glLineWidth(1)
        self._draw_cube_labels()
        GL.glEnable(GL.GL_LIGHTING)
        GL.glViewport(0, 0, int(w * ratio), int(h * ratio))

    def _cube_textures(self) -> dict:
        """One RGBA label texture per face, rebuilt when the theme changes."""
        if self._cube_tex_key == self.theme.name:
            return self._cube_tex
        if self._cube_tex:
            GL.glDeleteTextures(list(self._cube_tex.values()))
        self._cube_tex = {}
        for name in viewcube.FACES:
            img = QImage(256, 128, QImage.Format_RGBA8888)
            img.fill(Qt.transparent)
            painter = QPainter(img)
            painter.setRenderHint(QPainter.TextAntialiasing)
            font = QFont()
            font.setPixelSize(52)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor.fromRgbF(*self.theme.cube_text))
            painter.drawText(QRectF(0, 0, 256, 128), Qt.AlignCenter, name)
            painter.end()
            tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, 256, 128, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            bytes(img.constBits()))
            self._cube_tex[name] = tex
        self._cube_tex_key = self.theme.name
        return self._cube_tex

    def _draw_cube_labels(self):
        textures = self._cube_textures()
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        GL.glColor3f(1, 1, 1)
        for name, (normal, right, _) in viewcube.FACES.items():
            n, r = np.array(normal, float), np.array(right, float)
            up = np.cross(n, r)  # the camera's up when looking straight at this face
            c = n * 1.02
            GL.glBindTexture(GL.GL_TEXTURE_2D, textures[name])
            GL.glBegin(GL.GL_QUADS)
            for (u, v), (sx, sy) in (((0, 1), (-1, -1)), ((1, 1), (1, -1)), ((1, 0), (1, 1)), ((0, 0), (-1, 1))):
                GL.glTexCoord2f(u, v)
                GL.glVertex3f(*(c + r * sx * 0.85 + up * sy * 0.425))
            GL.glEnd()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glDisable(GL.GL_BLEND)

    # under the cube: (key, icon, tip); turns are (axis, degrees)
    CUBE_BUTTONS = [(("roll", 90), "roll_left", "Roll the model a quarter turn anticlockwise on screen"),
                    (("up", -90), "turn_left", "Turn to see the side on the left"),
                    (("right", -90), "turn_up", "Turn to see the side above"),
                    (("right", 90), "turn_down", "Turn to see the side below"),
                    (("up", 90), "turn_right", "Turn to see the side on the right"),
                    (("roll", -90), "roll_right", "Roll the model a quarter turn clockwise on screen"),
                    ("views", "menu", "Saved views: save this one, or go back to one")]

    def _make_cube_buttons(self) -> dict:
        out = {}
        for key, drawn, tip in self.CUBE_BUTTONS:
            b = QToolButton(self)
            b.setProperty("drawn", drawn)
            b.setIconSize(QSize(16, 16))
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setFixedSize(18, 18)
            b.setFocusPolicy(Qt.NoFocus)
            b.setStyleSheet("QToolButton { padding: 0; border: none; border-radius: 4px; background: transparent; }"
                            "QToolButton:hover { background: rgba(128,136,150,80); }"
                            "QToolButton:pressed { background: rgba(128,136,150,130); }")
            if key == "views":
                b.clicked.connect(lambda _=False, b=b: self.views_menu.emit(b.mapToGlobal(b.rect().bottomLeft())))
            else:
                b.clicked.connect(lambda _=False, k=key: self.turn_view(*k))
            out[key] = b
        return out

    def _place_cube_buttons(self):
        x, y, size = self._cube_rect()
        buttons = list(getattr(self, "cube_buttons", {}).values())
        step = size / max(len(buttons), 1)
        for k, b in enumerate(buttons):
            b.move(int(x + k * step + (step - b.width()) / 2), y + size + 2)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_cube_buttons()

    def swing_to(self, back, right, ms: int = 450):
        """Turn the camera smoothly (about the same target) until it looks along -back with right
        to the right."""
        def turn():
            self.camera.back = np.asarray(back, float) / np.linalg.norm(back)
            self.camera.up = np.cross(self.camera.back, np.asarray(right, float))
            self.camera._orthonormalize()
        self._glide(turn, ms)

    def glide(self, change, ms: int = 260):
        """Move the camera as `change()` does, but smoothly from where it is now (at once where nobody
        is watching: headless)."""
        if self.gliding:
            self._glide(change, ms)
        else:
            self.finish_swing()
            change()
            self.update()

    def _glide(self, change, ms: int):
        self.finish_swing()
        start = self.camera.state()
        change()
        self._swing = (start, self.camera.state(), ms)
        self.camera.set_state(start)
        if not hasattr(self, "_swing_timer"):
            self._swing_timer = QTimer(self)
            self._swing_timer.setInterval(12)
            self._swing_timer.timeout.connect(self._swing_step)
            self._swing_clock = QElapsedTimer()
        self._swing_clock.start()
        self._swing_timer.start()

    def _swing_step(self, t: float | None = None):
        if getattr(self, "_swing", None) is None:
            return
        a, b, ms = self._swing
        if t is None:
            t = min(1.0, self._swing_clock.elapsed() / max(ms, 1))
        self.camera.set_state(b if t >= 1.0 else between(a, b, t * t * (3 - 2 * t)))  # eased
        if t >= 1.0:
            self._swing = None
            self._swing_timer.stop()
        self.update()

    def stop_swing(self):
        """Leave the camera where a swing in progress has brought it."""
        if getattr(self, "_swing", None) is not None:
            self._swing = None
            self._swing_timer.stop()

    def finish_swing(self):
        """Go straight to where a swing in progress is heading."""
        self._swing_step(1.0)

    def turn_view(self, axis: str, deg: float):
        """A quarter turn (or any) of the view about the screen's up or right axis, or a roll."""
        self.glide(lambda: self.camera.turn(axis, deg))

    def _snap_view(self, face: str):
        normal, right = viewcube.view_for(face)
        self.glide(lambda: self.camera.look_at_plane(self.camera.target, normal, right))

    # -- mouse
    def mousePressEvent(self, e):
        p = e.position()
        if self.sketch is not None or viewcube.inside(p.x(), p.y(), self._cube_rect()):
            self.finish_swing()
        else:
            self.stop_swing()  # (what is clicked is what is seen now)
        self.setFocus()
        if self.cheat_sheet is not None:
            self.cheat_sheet.hide()
        if self.fields is not None and self.fields.post:
            self.fields.stop()  # a click elsewhere puts away the boxes of the shape just drawn
        if self._typed_live() is not None:
            # A typed value is waiting for Enter: a click on the model confirms it.
            v = self.value_box.value()
            if v is None:
                self._on_box_cancelled()
            else:
                self._on_box_accepted(v)
            return
        if self._value_post is not None:
            self.dismiss_value_box()
        if self._press is not None and e.buttons() & ~e.button():
            return  # another button joins one already held (a chord, as FreeCAD orbits): same drag
        self._cube_press = e.button() == Qt.LeftButton and viewcube.inside(p.x(), p.y(), self._cube_rect())
        if e.button() == Qt.LeftButton and not self._cube_press:
            key = gimbal.pick(self, p.x(), p.y())
            if key is not None:  # a gimbal handle: drag it
                self._gimbal_drag = {"key": key, "start": (p.x(), p.y())}
                self.gimbal_dragged.emit(key, 0.0, "start")
                self.update()
                return
        if e.button() == Qt.LeftButton and not self._cube_press and section_view.near_handle(self, p.x(), p.y()):
            self._section_drag = (p.x(), p.y())  # the section's arrow: drag the cut along it
            return
        self._press = (p, e.button(), e.modifiers())
        self._last = p
        self._dragged = False
        self._arm_long_press(e)  # a finger or pen held still: a right-click
        self._box_origin = None
        self._drag_pivot = None
        # Ctrl+left drag in the model draws a selection box (a sketch starts one on empty space: start_box)
        if (e.button() == Qt.LeftButton and not self._cube_press and self.sketch is None
                and e.modifiers() & Qt.ControlModifier):
            self.start_box(p.x(), p.y())
            return
        # Drag-to-extrude: left-click on a selected planar face starts the drag
        if (e.button() == Qt.LeftButton and not self._cube_press
                and not (e.modifiers() & Qt.ShiftModifier) and self.sel_faces and self.mesh):
            face = self.pick_face(p.x(), p.y())
            if face in self.sel_faces:
                info = self.mesh.faces[face]
                if info.normal is not None:
                    self._extrude_state = {"face": face,
                                           "center": np.array(info.center, float),
                                           "normal": np.array(info.normal, float),
                                           "start_screen": (p.x(), p.y()),
                                           "outline": self._face_outline(face)}
                    self._extrude_dist = 0.0
                else:  # a curved face moves out (or in) along its normal everywhere: an offset
                    self._extrude_state = self._curved_drag(face, p.x(), p.y())
                    self._extrude_dist = 0.0
        # Drag a sketch region (or its arrow) to extrude it
        if (e.button() == Qt.LeftButton and not self._cube_press and self.sketch is None
                and self._extrude_state is None and self.region_drag is not None
                and not (e.modifiers() & (Qt.AltModifier | Qt.ShiftModifier | Qt.ControlModifier))):
            on_arrow = self.on_region_arrow(p.x(), p.y())
            target = None
            if on_arrow or self.mesh is None or self.pick_edge(p.x(), p.y()) is None:
                target = self.region_drag(p.x(), p.y(), on_arrow)
            if target is not None:
                c, n = np.asarray(target["center"], float), np.asarray(target["normal"], float)
                axis = c  # the arrow's own line, or the line through the pressed point of the region
                if not on_arrow:
                    o, r = self.camera.ray(p.x(), p.y(), self.width(), self.height())
                    hit = ray_plane(o, r, c, n)
                    if hit is not None:
                        axis = np.asarray(hit, float)
                self._extrude_state = {"face": None, "center": c, "normal": n, "axis": axis,
                                       "start_screen": (p.x(), p.y()), "segments": target["segments"],
                                       "corners": target.get("corners", []), "region": target,
                                       "on_arrow": on_arrow}
                self._extrude_dist = 0.0
                return
        # Drag-to-fillet: left drag (no modifier keys) on a picked/selected edge.
        # Takes priority over orbit, so a left drag on an edge fillets instead of rotating.
        if (e.button() == Qt.LeftButton and not self._cube_press and self.sketch is None
                and not (e.modifiers() & (Qt.AltModifier | Qt.ShiftModifier))
                and self.mesh is not None and len(self.mesh.edges)):
            edge = self.pick_edge(p.x(), p.y())
            if edge is not None and (edge in self.sel_edges or not self.sel_edges):
                sel = sorted(self.sel_edges) if self.sel_edges else [edge]
                mids = [tuple(map(float, self.mesh.edges[i].mid)) for i in sel]
                self._fillet_state = {
                    "mids": mids,
                    "away": self._edge_away(sel[0]),
                    "tangent": self._edge_tangent(sel[0]),
                    "start_screen": (p.x(), p.y()),
                    "radius": 0.0,
                    "kind": "fillet",
                    "dir": None,  # world direction the value box sits along (follows the drag)
                }
        # Presets other than rCad's own: a plain left drag that grabs nothing draws a selection box
        if (e.button() == Qt.LeftButton and not self._cube_press and self.sketch is None
                and not navigation.PRESETS.get(self.nav.preset, navigation.PRESETS["rcad"]).left_orbits
                and not e.modifiers() & (Qt.AltModifier | Qt.ShiftModifier)
                and self._extrude_state is None and self._fillet_state is None):
            self.start_box(p.x(), p.y())
        # Sketch drag: report a plain left press in sketch mode to the app
        if (e.button() == Qt.LeftButton and not self._cube_press
                and self.sketch is not None
                and not (e.modifiers() & (Qt.AltModifier | Qt.ShiftModifier))):
            self.sketch_mouse.emit("press", p.x(), p.y())

    def mouseDoubleClickEvent(self, e):
        """The second press of a double-click: a press like any other, but its release reports
        a double-click instead of a click."""
        self.mousePressEvent(e)
        self._double = e.button() == Qt.LeftButton and self._press is not None

    def start_box(self, x: float, y: float):
        """Let the current left drag draw a selection box from (x, y)."""
        self._box_origin = (float(x), float(y))

    def _box_rect(self, p) -> QRect:
        x0, y0 = self._box_origin
        return QRect(int(min(x0, p.x())), int(min(y0, p.y())), int(abs(p.x() - x0)), int(abs(p.y() - y0)))

    def event(self, e):
        if self.touch_event(e):  # pinch, two-finger pan and roll, touchpad gestures
            return True
        return super().event(e)

    def mouseMoveEvent(self, e):
        p = e.position()
        self._long_press_moved(p.x(), p.y())
        if self._gimbal_drag is not None:
            g, spec = self._gimbal_drag, self.gimbal_spec()
            if spec is not None:
                amount = gimbal.drag_amount(self, spec, g["key"], g["start"], (p.x(), p.y()))
                self.gimbal_dragged.emit(g["key"], amount, "move")
            return
        if self._section_drag is not None:
            amount = section_view.drag_amount(self, self._section_drag, (p.x(), p.y()))
            self._section_drag = (p.x(), p.y())
            if amount:
                self.section_dragged.emit(amount)
            return
        if self._press is None:
            r = self._cube_rect()
            over = viewcube.inside(p.x(), p.y(), r)
            hover = viewcube.pick(viewcube.rotation(self.camera), p.x(), p.y(), r) if over else None
            if hover != self.cube_hover:
                self.cube_hover = hover
                self.update()
            if not over:
                self.hovered.emit(p.x(), p.y())
            return
        self.hovered.emit(p.x(), p.y())
        pos0, btn, mods = self._press
        d = p - self._last
        if (p - pos0).manhattanLength() > DRAG_PX:
            self._dragged = True
        self._last = p
        if not self._dragged:
            return
        if self._box_origin is not None and e.buttons() != Qt.LeftButton:
            self._box_origin = None  # another button joined: a chord that navigates, not a box
            self.rubber.hide()
        if self._box_origin is not None:
            r = self._box_rect(p)
            self.rubber.setGeometry(QRect(r.topLeft(), r.size().expandedTo(QSize(1, 1))))
            self.rubber.show()
            return
        # Sketch drag: report a plain left drag in sketch mode to the app.
        # Takes priority over orbit/pan so a left drag moves geometry, not the camera.
        if (btn == Qt.LeftButton and self.sketch is not None
                and not (mods & (Qt.AltModifier | Qt.ShiftModifier))):
            self.sketch_mouse.emit("move", p.x(), p.y())
            return
        alt = bool(mods & Qt.AltModifier)
        # Drag-to-extrude takes priority: if a face is being dragged, ignore orbit/pan
        if self._extrude_state is not None and self._extrude_state.get("typed"):
            pass  # a typed value overrides the mouse until Enter or Esc
        elif self._fillet_state is not None and self._fillet_state.get("typed"):
            pass
        elif self._extrude_state is not None:
            # Screen-space drag: project cursor movement onto the face normal's
            # screen projection, then convert px to world units at the face depth.
            # (Projecting the cursor ray onto the plane reads ~0 in an ortho view,
            # where the ray offset is parallel to the image plane.)
            c, n = self._extrude_state["center"], self._extrude_state["normal"]
            r, u, b = self.camera.right, self.camera.up, self.camera.back
            nx, ny = float(n @ r), float(n @ u)  # normal in screen space
            p0 = self._extrude_state["start_screen"]
            dx, dy = float(p.x() - p0[0]), float(p0[1] - p.y())  # screen y up
            d_px = dx * nx + dy * ny
            if abs(d_px) < 1e-9:
                self._extrude_dist = 0.0  # face edge-on: no depth component
            else:
                depth = max(1.0, abs(float(np.dot(c - self.camera.eye, b))))
                px_per_world = self.height() / (2.0 * depth * FOV_TAN)
                self._extrude_dist = d_px / px_per_world
                if self._extrude_state.get("region") is not None:
                    # the arrow follows the pointer exactly: the nearest points of the axis and the pointer's ray
                    a = self._extrude_state["axis"]
                    t0, t1 = self._axis_param(a, n, *p0), self._axis_param(a, n, p.x(), p.y())
                    if t0 is not None and t1 is not None:
                        self._extrude_dist = t1 - t0
        elif self._fillet_state is not None:
            # Drag across the edge on screen: toward the body rounds it (fillet), away from
            # the body bevels it (chamfer). Movement along the edge doesn't count.
            st = self._fillet_state
            p0 = st["start_screen"]
            d_world, st["dir"] = self._edge_drag(st, float(p.x() - p0[0]), float(p0[1] - p.y()))
            st["radius"] = abs(d_world)
            st["kind"] = "chamfer" if d_world > 0 else "fillet"
            self.fillet_preview.emit(st["radius"], st["mids"], st["kind"])
        else:
            self.navigate(e.buttons(), mods, d.x(), d.y())
        self.update()

    def navigate(self, buttons, mods, dx: float, dy: float):
        """Orbit, pan or zoom for a drag of (dx, dy) px with `buttons` held, as the preset says."""
        what = "orbit" if self._cube_press else navigation.action(
            self.nav.preset, buttons, mods, sketching=not self.left_orbits)
        if what == "orbit":
            if self._drag_pivot is None:
                p0 = self._press[0] if self._press is not None else None
                at = (self.model_point(p0.x(), p0.y()) if self.nav.orbit_at_pointer and p0 is not None
                      and not self._cube_press else None)
                self._drag_pivot = self.pivot if at is None else at
            pivot = self._drag_pivot
            self.camera.orbit(-dx * 0.4, -dy * 0.4, pivot=None if pivot is None else pivot)
        elif what == "pan":
            self.camera.pan(dx, dy, self.height())
        elif what == "zoom":
            p0 = self._press[0] if self._press is not None else None
            steps = -dy / 25.0
            if self.nav.zoom_at_pointer and p0 is not None:
                if self._drag_pivot is None:
                    self._drag_pivot = self._wheel_point(p0.x(), p0.y())
                self.camera.zoom_at(steps, self._drag_pivot)
            else:
                self.camera.zoom(steps)

    def _edge_drag(self, st, dx: float, dy: float):
        """(signed world distance, box direction) for a screen drag (dx, dy; y up) on an edge.

        Positive is a pull away from the body. The drag counts only across the edge on screen;
        "away" is the side the edge's away-from-material direction shows on. When that barely
        shows (the direction points at the viewer), dragging up the screen counts as pulling."""
        c = np.asarray(st["mids"][0], float)
        away, t = st["away"], st.get("tangent")
        w, h = self.width(), self.height()
        step = max(1e-3 * self.camera.dist, 1e-4)
        s0 = self.camera.project(c.reshape(1, 3), w, h)[0]

        def on_screen(v):  # screen px (y up) per world mm along v, perspective included
            q = self.camera.project((c + v * step).reshape(1, 3), w, h)[0] - s0
            return np.array([q[0], -q[1]]) / step

        depth = max(1.0, abs(float(np.dot(c - self.camera.eye, self.camera.back))))
        px_per_mm = h / (2.0 * depth * FOV_TAN)
        tv = on_screen(t) if t is not None else np.zeros(2)
        n = float(np.hypot(*tv))
        m = np.array([-tv[1], tv[0]]) / n if n > 1e-3 * px_per_mm else np.array([0.0, 1.0])
        across = float(on_screen(away) @ m) if away is not None else 0.0  # px per mm pulled
        if abs(across) >= 0.3 * px_per_mm:
            d_world = (dx * m[0] + dy * m[1]) / across
            box_dir = away * (1.0 if d_world > 0 else -1.0)
        else:  # away barely shows: up the screen is a pull
            up = 1.0 if (m[1] > 1e-6 or (abs(m[1]) <= 1e-6 and m[0] > 0)) else -1.0
            d_world = up * (dx * m[0] + dy * m[1]) / px_per_mm
            box_dir = None
        return d_world, box_dir

    # -- value box (type while dragging)
    def _axis_param(self, c, n, x, y):
        """Distance along the line c + t n to the point nearest the ray through screen (x, y);
        None when the line is seen end-on."""
        o, r = self.camera.ray(x, y, self.width(), self.height())
        o, r = np.asarray(o, float), np.asarray(r, float)
        b = float(n @ r)
        den = float(n @ n) * float(r @ r) - b * b
        if den < 1e-6 * float(r @ r):
            return None
        w0 = c - o
        return float((b * (w0 @ r) - float(r @ r) * (w0 @ n)) / den)

    def _typed_live(self):
        """'extrude' or 'fillet' when a drag's value was typed and awaits Enter, else None."""
        if self._extrude_state is not None and self._extrude_state.get("typed"):
            return "extrude"
        if self._fillet_state is not None and self._fillet_state.get("typed"):
            return "fillet"
        return None

    def _value_info(self):
        """(kind, base point, direction, value mm, live) for the value box, or None."""
        if self._extrude_state is not None and (self._dragged or self._extrude_state.get("typed")):
            s = self._extrude_state
            return "extrude", s["center"], s["normal"], self._extrude_dist, True
        if self._fillet_state is not None and (self._dragged or self._fillet_state.get("typed")):
            s = self._fillet_state
            return s["kind"], np.asarray(s["mids"][0], float), s["dir"], s["radius"], True
        if self._value_post is not None:
            p = self._value_post
            return p["kind"], p["base"], p["dir"], p["value"], False
        return None

    def _sync_value_box(self):
        info = self._value_info()
        box = self.value_box
        if info is None:
            box.hide()
            self.op_buttons.hide()
            return
        kind, base, direction, value, live = info
        if live and abs(value) < 1e-4 and not box.typing:
            box.hide()
            return
        tip = np.asarray(base, float)
        if direction is not None:
            tip = tip + value * np.asarray(direction, float)
        s = self.camera.project(tip.reshape(1, 3), self.width(), self.height())[0]
        if np.isnan(s[0]) or np.isnan(s[1]):
            box.hide()
            return
        box.set_kind(kind)
        box.show_value(value)
        x = min(int(s[0]) + 12, max(self.width() - box.width() - 2, 0))
        y = min(max(int(s[1]) - 12, 2), max(self.height() - box.height() - 2, 0))
        box.move(x, y)
        box.show()
        box.raise_()
        ops = self.op_buttons
        if kind == "extrude" and self.extrude_op is not None and self._value_post is not None:
            ops.set_current(self.extrude_op)
            ops.adjustSize()
            ops.move(min(x, max(self.width() - ops.width() - 2, 0)), min(y + box.height() + 3,
                                                                         max(self.height() - ops.height() - 2, 0)))
            ops.show()
            ops.raise_()
        else:
            ops.hide()

    def focusNextPrevChild(self, forward):
        # Tab moves between value boxes, never out of the view while one is up.
        if (self.fields is not None and self.fields.active) or self._value_info() is not None:
            return False
        return super().focusNextPrevChild(forward)

    def _sync_fields(self):
        """Keep the boxes of a just-drawn shape next to it as the view moves."""
        f = self.fields
        if f is None or not f.active or not f.post or f.anchor is None:
            return
        s = self.camera.project(np.asarray(f.anchor, float).reshape(1, 3), self.width(), self.height())[0]
        if not (np.isnan(s[0]) or np.isnan(s[1])):
            f.place(float(s[0]), float(s[1]))

    def keyPressEvent(self, e):
        text = e.text()
        f = self.fields
        if f is not None and f.active and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            if e.key() in (Qt.Key_Tab, Qt.Key_Backtab):
                f.next(e.key() == Qt.Key_Tab and not e.modifiers() & Qt.ShiftModifier)
                return
            if e.key() in (Qt.Key_Return, Qt.Key_Enter):
                f.accept()
                return
            if text and text.isprintable() and not text.isspace() and self._starts_value(text):
                f.type_char(text)
                return
        if (self._value_info() is not None and text and text.isprintable() and not text.isspace()
                and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)
                and self._starts_value(text)):
            if self._extrude_state is not None:
                self._extrude_state["typed"] = True
            elif self._fillet_state is not None:
                self._fillet_state["typed"] = True
            self.value_box.start_typing(text)
            self.update()
            return
        if e.key() == Qt.Key_P and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            self.toggle_planes()  # (typing into a value box above takes the key first)
            return
        if e.key() == Qt.Key_Delete and self.sketch is not None:
            self.delete_key.emit()
            return
        if e.key() == Qt.Key_Q and self.sketch is not None and not e.modifiers() & (
                Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            self.construction_key.emit()
            return
        if self.shortcut_handler is not None and self.shortcut_handler(e):
            return
        super().keyPressEvent(e)

    def _starts_value(self, text: str) -> bool:
        """True if a typed character can begin a value: a digit, sign, point or bracket, or the first
        letter of a variable. Other letters are left to the shortcuts."""
        if not text.isalpha():
            return True
        return any(name.startswith(text) for name in self.variables_source())

    def _on_box_edited(self, mm: float):
        kind = self._typed_live()
        if kind == "extrude":
            self._extrude_dist = mm
        elif kind == "fillet" and mm > 1e-4:
            st = self._fillet_state
            st["radius"] = mm
            self.fillet_preview.emit(mm, st["mids"], st["kind"])
        self.update()

    def _on_box_accepted(self, mm: float):
        kind = self._typed_live()
        if kind == "extrude":
            self._extrude_dist = mm
            self._finish_extrude()
        elif kind == "fillet":
            self._fillet_state["radius"] = mm
            self._finish_fillet()
        elif self._value_post is not None:
            self._value_post["value"] = mm
            self.value_edit.emit(self._value_post["kind"], mm)
        self.value_box.end_typing()
        self.setFocus()
        self.update()

    def _on_box_scrubbed(self, mm: float):
        if self._typed_live() is not None:
            self._on_box_edited(mm)
        elif self._value_post is not None:
            self._value_post["value"] = mm
            self.value_scrub.emit(self._value_post["kind"], mm)
            self.update()

    def _on_box_scrub_finished(self, mm: float):
        if self._typed_live() is None and self._value_post is not None:
            self._value_post["value"] = mm
            self.value_edit.emit(self._value_post["kind"], mm)
            self.value_box.end_typing()
            self.setFocus()
            self.update()

    def _on_box_cancelled(self):
        if self._extrude_state is not None:
            self._extrude_state = None
            self._extrude_dist = 0.0
        if self._fillet_state is not None:
            self._fillet_state = None
            self.fillet_cancel.emit()
        self.dismiss_value_box()
        self.setFocus()

    def dismiss_value_box(self):
        """Hide the value box left on the model after a drag."""
        self._value_post = None
        self.extrude_op = None
        self.value_box.end_typing()
        self.value_box.hide()
        self.op_buttons.hide()
        self.update()

    def set_post_value(self, mm: float):
        """Show a different value in the post-drag box (e.g. after the app reverted an edit)."""
        if self._value_post is not None:
            self._value_post["value"] = mm
            self.value_box.end_typing()
            self.update()

    def _finish_extrude(self):
        st = self._extrude_state
        c, n = st["center"], st["normal"]
        d = self._extrude_dist
        self._extrude_state = None
        self._extrude_dist = 0.0
        # Set before emitting so the app can dismiss the box if the commit fails.
        self._value_post = {"kind": "extrude", "base": c, "dir": n, "value": d} if abs(d) >= 0.01 else None
        if st.get("region") is not None:
            self.region_extrude.emit(d, st["region"])
            return
        if st.get("curved") is not None:
            self.offset_commit.emit(d, st["face"])
            return
        self.extrude_commit.emit(d, tuple(map(float, c)), tuple(map(float, n)))

    def _finish_fillet(self):
        st = self._fillet_state
        self._fillet_state = None
        r = st["radius"]
        if r > 1e-4:  # (a 0 radius leaves any extrude box from the same press alone)
            self._value_post = {"kind": st["kind"], "base": np.asarray(st["mids"][0], float),
                                "dir": st["dir"], "value": r}
        self.fillet_commit.emit(r, st["mids"], st["kind"])  # 0 rolls back a live preview

    def mouseReleaseEvent(self, e):
        self._cancel_long_press()
        if self._gimbal_drag is not None:
            g, self._gimbal_drag = self._gimbal_drag, None
            self.gimbal_dragged.emit(g["key"], 0.0, "end")
            self.update()
            return
        if self._section_drag is not None:
            self._section_drag = None
            return
        if self._press is not None and e.buttons() != Qt.NoButton and self._dragged:
            return  # a chord: the drag goes on until the last button comes up
        if self._drag_pivot is not None and self.pivot is None:
            self.update()  # put away the mark of an orbit-about-the-pointer drag
        self._drag_pivot = None
        double, self._double = self._double, False
        if self._box_origin is not None and self._press is not None and self._dragged:
            p, (x0, y0) = e.position(), self._box_origin
            self._box_origin = None
            self.rubber.hide()
            mods = self._press[2]
            self._press = None
            self.box_selected.emit(min(x0, p.x()), min(y0, p.y()), max(x0, p.x()), max(y0, p.y()), mods)
            self.update()
            return
        self._box_origin = None
        self.rubber.hide()
        if self._press is not None and not self._dragged:
            p = e.position()
            if self._cube_press and double:
                self.glide(self.frame_all)  # double-click the cube: fit the model, looking the same way
            elif self._cube_press:
                face = viewcube.pick(viewcube.rotation(self.camera), p.x(), p.y(), self._cube_rect())
                if face:
                    self._snap_view(face)
            elif double:
                self.double_clicked.emit(p.x(), p.y(), self._press[2])
            elif (self._extrude_state is not None and self._extrude_state.get("on_arrow")
                  and self._extrude_state.get("region") is not None):
                st, self._extrude_state = self._extrude_state, None
                self.region_arrow_clicked.emit(st["region"])  # a click on the arrow: the last distance again
            else:
                self.clicked.emit(p.x(), p.y(), self._press[1], self._press[2])
        # Commit drag-to-extrude / drag-to-fillet, unless a typed value awaits Enter
        if self._extrude_state is not None and not self._extrude_state.get("typed"):
            if self._dragged:
                self._finish_extrude()
            else:
                self._extrude_state = None
            self.update()
        if self._fillet_state is not None and not self._fillet_state.get("typed"):
            if self._dragged:
                self._finish_fillet()
            else:
                self._fillet_state = None
            self.update()
        # Commit sketch drag
        if (self._press is not None and self._dragged and self._press[1] == Qt.LeftButton
                and self.sketch is not None
                and not (self._press[2] & (Qt.AltModifier | Qt.ShiftModifier))):
            self.sketch_mouse.emit("release", e.position().x(), e.position().y())
        self._press = None
        self._cube_press = False

    def paintEvent(self, e):
        super().paintEvent(e)
        self._sync_plane_labels()
        self._sync_dim_labels()
        self._sync_value_box()
        self._sync_fields()
        for hook in self.paint_hooks:
            hook()

    def dim_items(self, cid) -> set:
        """The sketch items constraint `cid` measures, as ("p" | "l" | "c" | "a", index); a distance
        between a line's two ends brings the line too."""
        sk = self.sketch
        if cid is None or sk is None or not 0 <= cid < len(sk.constraints):
            return set()
        from .sketch import CONSTRAINT_KINDS
        c = sk.constraints[cid]
        items = {(t, r) for t, r in zip(CONSTRAINT_KINDS[c.kind][0], c.refs)}
        if c.kind == "distance":
            ends = set(c.refs)
            items |= {("l", i) for i, ab in enumerate(sk.lines) if set(ab) == ends}
        return items

    def set_dim_hover(self, cid):
        if cid != self.dim_hover:
            self.dim_hover = cid
            self._restyle_dims()
            self.update()

    REMOVED = (1.0, 0.24, 0.24)  # the pieces trim would take away
    PROJECTED = (0.85, 0.55, 1.0)  # model edges projected into the sketch

    # kind -> symbol
    MARKS = {
        "horizontal": "H", "vertical": "V",
        "phorizontal": "H", "pvertical": "V",
        "parallel": "∥", "perpendicular": "⊥",
        "equal": "=",
        "coincident": "●", "point_on_line": "∈",
        "point_on_circle": "∈", "point_on_arc": "∈",
        "point_on_spline": "∈",
        "point_on_ellipse": "∈",
        "midpoint": "M",
        "tangent": "T", "tangent_arcs": "T",
        "tangent_spline": "T",
        "touch_circle": "T", "touch_arc": "T",
        "symmetry": "⇋", "fixed": "Fix",
        "expression": "ƒ",
        "equal_radius": "=R", "equal_radius_ca": "=R",
        "equal_radius_aa": "=R",
    }

    def lit_color(self):
        """What a dimension or mark under the pointer (or picked) holds, and its border: the colour of what is
        selected. Red is only for constraints that clash."""
        return tuple(self.theme.sketch_select)

    def _mark_spots(self, cid, c):
        """Where constraint c's marks go: [(screen x, y)], beside the geometry it holds."""
        sk, w, h = self.sketch, self.width(), self.height()
        pl = sk.plane

        def screen(uv):
            q = self.camera.project(np.array(pl.to3d(*uv), float).reshape(1, 3), w, h)[0][:2]
            return None if np.isnan(q).any() else q

        def beside_line(li):  # off the middle of the line, on one side
            a, b = (screen(sk.points[i]) for i in sk.lines[li])
            if a is None or b is None:
                return None
            d = b - a
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            if n[1] > 0 or (abs(n[1]) < 1e-9 and n[0] < 0):
                n = -n  # above (or right of) the line on screen
            return (a + b) / 2 + 13 * n

        def beside_point(pi):
            q = screen(sk.points[pi])
            return None if q is None else q + np.array([9.0, -16.0])

        def beside_curve(t, i):  # just outside the top of a circle, or the middle of an arc
            if t == "c":
                (cu, cv), rad = sk.points[sk.circles[i][0]], sk.circles[i][1]
                q = screen((cu, cv + rad))
                return None if q is None else q + np.array([0.0, -12.0])
            q = screen(sk.arc_polyline(i, 3)[1])
            return None if q is None else q + np.array([0.0, -12.0])

        k, r = c.kind, c.refs
        if k in ("horizontal", "vertical"):
            spots = [beside_line(r[0])]
        elif k in ("parallel", "perpendicular", "equal"):
            spots = [beside_line(r[0]), beside_line(r[1])]
        elif k in ("coincident", "fixed", "point_on_line", "point_on_circle", "point_on_arc", "point_on_spline",
                   "point_on_ellipse",
                   "midpoint"):
            spots = [beside_point(r[0])]
        elif k in ("phorizontal", "pvertical", "expression", "symmetry"):  # between the two points
            a, b = screen(sk.points[r[0]]), screen(sk.points[r[1]])
            spots = [None if a is None or b is None else (a + b) / 2 + np.array([0.0, -14.0])]
        elif k in ("equal_radius", "equal_radius_ca", "equal_radius_aa"):
            types = {"equal_radius": "cc", "equal_radius_ca": "ca", "equal_radius_aa": "aa"}[k]
            spots = [beside_curve(t, i) for t, i in zip(types, r)]
        elif k == "tangent":
            shared = set(sk.lines[r[0]]) & set(sk.arcs[r[1]][1:])
            spots = [beside_point(min(shared))] if shared else []
        elif k == "tangent_arcs":
            shared = set(sk.arcs[r[0]][1:]) & set(sk.arcs[r[1]][1:])
            spots = [beside_point(min(shared))] if shared else []
        elif k in ("touch_circle", "touch_arc"):  # where the line touches
            (au, av), (bu, bv) = (sk.points[i] for i in sk.lines[r[0]])
            cu, cv = sk.points[sk.circles[r[1]][0] if k == "touch_circle" else sk.arcs[r[1]][0]]
            du, dv = bu - au, bv - av
            t = ((cu - au) * du + (cv - av) * dv) / max(du * du + dv * dv, 1e-300)
            q = screen((au + t * du, av + t * dv))
            spots = [None if q is None else q + np.array([9.0, -16.0])]
        elif k == "tangent_spline":
            ends = {sk.splines[r[1]][0], sk.splines[r[1]][-1]}
            spots = [beside_point(p) for p in sorted(set(sk.lines[r[0]]) & ends)]
        else:
            spots = []
        return [q for q in spots if q is not None]

    def _sync_marks(self):
        """A small symbol for each constraint that has no dimension label, beside what it holds.
        Marks that land on the same spot line up side by side."""
        sk = self.sketch
        wanted = []
        if sk is not None and self.show_marks:
            seen = set()
            held = sk.projected_points()
            for cid, c in enumerate(sk.constraints):
                if c.kind not in self.MARKS:
                    continue
                if c.kind == "fixed" and c.refs[0] in held:
                    continue  # projected geometry shows by its colour, not by a Fix on every point
                if c.group:
                    if (c.group, c.kind) in seen:
                        continue  # an offset's parallels: one shown for all
                    seen.add((c.group, c.kind))
                try:
                    wanted += [(cid, c.kind, q) for q in self._mark_spots(cid, c)]
                except (IndexError, KeyError):
                    continue
        while len(self._mark_labels) < len(wanted):
            lbl = DimLabel(self, mark=True)
            lbl.setToolTip("")
            self._mark_labels.append(lbl)
        taken: dict = {}
        for lbl, (cid, kind, q) in zip(self._mark_labels, wanted):
            lbl.cid = cid
            lbl.setText(self.MARKS[kind])
            lbl.setToolTip(f"{kind.replace('_', ' ')} (click to select, right-click to delete)")
            lbl.setAttribute(Qt.WA_TransparentForMouseEvents, not self.marks_clickable)
            lbl.adjustSize()
            key = (int(q[0]) // 12, int(q[1]) // 12)
            x = taken.get(key, int(q[0] - lbl.width() / 2))
            taken[key] = x + lbl.width() + 2
            lbl.move(x, int(q[1] - lbl.height() / 2))
            lbl.show()
            lbl.raise_()
        for lbl in self._mark_labels[len(wanted):]:
            lbl.hide()
            lbl.cid = -1

    def set_dim_active(self, cid):
        self.dim_active = cid
        self._restyle_dims()
        self.update()

    def restyle(self):
        """The colours of what lies over the view, after a change of theme."""
        self._restyle_dims()
        for b in self.cube_buttons.values():
            b.setIcon(icons.icon(b.property("drawn")))

    def _restyle_dims(self):
        for lbl in self._dim_labels + self._mark_labels:
            if lbl.cid < 0:
                continue
            lbl.set_look("conflict" if lbl.cid in self.conflicts
                         else "active" if lbl.cid in (self.dim_active, self.sel_constraint)
                         else "hover" if lbl.cid == self.dim_hover else "normal")

    def _sync_dim_labels(self):
        self._sync_marks()
        if self.sketch is None:
            for lbl in self._dim_labels:
                lbl.hide()
            self.dim_hover = None
            return
        pl = self.sketch.plane
        w, h = self.width(), self.height()
        positions = []
        groups = set()
        for cid, c in enumerate(self.sketch.constraints):
            if c.value is None:
                continue
            if c.group:
                if c.group in groups:
                    continue  # an offset's distances: one label edits them all
                groups.add(c.group)
            try:
                mid = dimension_spot(self.sketch, c)
                if mid is None:
                    continue
                pt = np.array(pl.to3d(*mid), dtype=float).reshape(1,3)
                sx, sy = self.camera.project(pt, w, h)[0][:2]
                if np.isnan(sx) or np.isnan(sy):
                    continue
                prefix = {"radius": "R ", "diameter": "Ø ", "angle": "∠ "}.get(c.kind, "")
                shown = format_angle(c.value) if c.kind == "angle" else self.unit.fmt(c.value)
                if c.expression is not None:  # follows variables: show the formula too
                    shown = f"{c.expression} = {shown}"
                positions.append((cid, int(sx), int(sy), prefix + shown))
            except Exception:
                continue
        while len(self._dim_labels) < len(positions):
            self._dim_labels.append(DimLabel(self))
        for idx, (cid, x, y, text) in enumerate(positions):
            lbl = self._dim_labels[idx]
            lbl.cid = cid
            lbl.setText(text)
            lbl.move(x, y)
            lbl.adjustSize()
            lbl.show()
            lbl.raise_()
        for idx in range(len(positions), len(self._dim_labels)):
            self._dim_labels[idx].hide()
            self._dim_labels[idx].cid = -1
        shown = {p[0] for p in positions} | {l.cid for l in self._mark_labels if not l.isHidden()}
        if self.dim_hover is not None and self.dim_hover not in shown:
            self.dim_hover = None  # its label went away under the pointer
        self._restyle_dims()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            self.scrolled.emit(e.position().x(), e.position().y(), e.angleDelta().y(), e.modifiers())
            e.accept()
            self.update()
            return
        self.finish_swing()
        steps = e.angleDelta().y() / 120 * (-1 if self.nav.reverse_wheel else 1)
        if self.nav.zoom_at_pointer:
            self.camera.zoom_at(steps, self._wheel_point(e.position().x(), e.position().y()))
        else:
            self.camera.zoom(steps)
        self.update()


def dimension_spot(sk, c):
    """Where (sketch u, v) dimension `c` shows its value, or None for kinds without a label."""
    if c.kind == "distance":
        a, b = sk.points[c.refs[0]], sk.points[c.refs[1]]
        mid = ((a[0]+b[0])/2, (a[1]+b[1])/2)
    elif c.kind == "spacing":
        p = sk.points[c.refs[0]]
        a = sk.points[sk.lines[c.refs[1]][0]]
        bb = sk.points[sk.lines[c.refs[1]][1]]
        ax, ay = a; bx, by = bb
        px_, py_ = p
        t = ((px_-ax)*(bx-ax)+(py_-ay)*(by-ay))/( (bx-ax)**2+(by-ay)**2 + 1e-12)
        t=max(0,min(1,t))
        foot=(ax+t*(bx-ax), ay+t*(by-ay))
        mid=((p[0]+foot[0])/2,(p[1]+foot[1])/2)
    elif c.kind == "diameter":
        center = sk.points[sk.circles[c.refs[0]][0]]
        mid = (center[0]+0.5, center[1])
    elif c.kind == "radius_gap":  # between the circles, on their right
        (cc, r0), (_, r1) = (sk.circles[i] for i in c.refs)
        centre = sk.points[cc]
        mid = (centre[0] + (r0 + r1) / 2, centre[1])
    elif c.kind == "radius":
        mid = sk.arc_polyline(c.refs[0], 3)[1]  # the arc's middle
    elif c.kind == "angle":
        mid = _angle_spot(sk, *c.refs)
    else:
        return None
    return mid


def _angle_spot(sk, l0, l1):
    """Where an angle's label goes: inside the corner the two lines make, a little way from it."""
    (a0, b0), (a1, b1) = (np.asarray(sk.points[i], float) for i in sk.lines[l0]), \
        (np.asarray(sk.points[i], float) for i in sk.lines[l1])
    d0, d1 = b0 - a0, b1 - a1
    den = d0[0] * d1[1] - d0[1] * d1[0]
    m0, m1 = (a0 + b0) / 2, (a1 + b1) / 2
    if abs(den) < 1e-12:
        return tuple((m0 + m1) / 2)
    t = ((a1 - a0)[0] * d1[1] - (a1 - a0)[1] * d1[0]) / den
    corner = a0 + t * d0
    u0, u1 = m0 - corner, m1 - corner
    n0, n1 = np.linalg.norm(u0), np.linalg.norm(u1)
    if n0 < 1e-9 or n1 < 1e-9:
        return tuple(corner)
    bis = u0 / n0 + u1 / n1
    nb = np.linalg.norm(bis)
    reach = 0.35 * min(n0, n1, 40.0)
    return tuple(corner + (bis / nb if nb > 1e-9 else u0 / n0) * reach)
