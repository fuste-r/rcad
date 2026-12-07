"""2D drawings: the model's standard views (front, top, side and a 3D view) laid out on a sheet with
hidden lines dashed, overall dimensions, hole callouts, centre marks and lines, notes, a border and a
title block.

A hole seen end on is called out as a drawing says it ("4× Ø6.6 THRU", "⌴ Ø11 DEEP 6", "⌵ Ø12.6 × 90°",
"M6x1 DEEP 12"): what it is comes from the model's faces (`find_holes`: the round and coned faces
round one axis), and a thread from the thread step that cut it (`threads`, see make_sheet).

A drawing is made from the model as it is, each time it is opened, so it is always up to date. The
sheet is plain lines, polylines, arrowheads and text in millimetres on the paper (origin at the
bottom left, y up); the same sheet is drawn on screen and written to SVG, PDF and DXF."""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field

import numpy as np

PAPERS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "A2": (594.0, 420.0), "Letter": (279.4, 215.9)}
SCALES = [10, 5, 2, 1, 1 / 2, 1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 1 / 200, 1 / 500, 1 / 1000]
MARGIN = 10.0
TITLE_W, TITLE_H = 120.0, 28.0
GAP = 22.0  # between views (room for dimensions)
TEXT = 3.5  # dimension text height (mm on the paper)

# where each view looks from (unit direction from the model to the eye) and which way is up
VIEWS = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "iso": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
}
NAMES = {"flat": "Flat pattern", "front": "Front", "top": "Top", "right": "Right", "left": "Left", "bottom": "Bottom", "iso": "3D view"}


@dataclass
class View:
    name: str
    visible: list  # polylines [(N, 2) arrays] in model mm, centred on the view's middle
    hidden: list
    circles: list  # (centre (2,), radius) of whole visible circles (holes, bosses)
    box: tuple  # (x0, y0, x1, y1) of the visible lines
    at: tuple = (0.0, 0.0)  # where its middle is on the paper (mm)
    cut_faces: list = field(default_factory=list)  # a section view's cut faces (3D), hatched on the sheet
    frame: tuple | None = None  # (centre, x, y): model point -> view ((p - centre) . x, (p - centre) . y)
    label: str = ""  # shown under it (its name by default)
    zoom: float = 1.0  # a detail view: its scale is the sheet's times this
    thin: list = field(default_factory=list)  # thin lines of its own (a detail's hatching), view coordinates
    cut_at: np.ndarray | None = None  # a section view: a point on its cutting plane (3D)
    parent: str = ""  # a detail view: the view it enlarges
    mid: np.ndarray | None = None  # set when placed: the view point at its middle on the paper (`at`)
    letter: str = ""  # a section view's letter (A for Section A–A)
    dims_off: int = 0  # how many hand-placed dimensions no longer end on a corner (see _hand_dimension)

    def paper(self, pts, scale: float) -> np.ndarray:
        """View coordinates -> paper mm."""
        return (np.asarray(pts, float) - self.mid) * scale * self.zoom + np.asarray(self.at)

    def from_paper(self, pts, scale: float) -> np.ndarray:
        return (np.asarray(pts, float) - np.asarray(self.at)) / (scale * self.zoom) + self.mid

    def to_view(self, p3) -> np.ndarray:
        """A model point -> view coordinates."""
        c, x, y = self.frame
        d = np.asarray(p3, float) - c
        return np.array([d @ x, d @ y])

    def to_model(self, p2) -> np.ndarray:
        """View coordinates -> a model point on the plane through the view's centre, square to its eye."""
        c, x, y = self.frame
        return c + x * float(p2[0]) + y * float(p2[1])

    def corners(self) -> np.ndarray:
        """Points a hand-placed dimension snaps to: the ends of its lines and the centres of its circles."""
        pts = [p[k] for p in self.visible for k in (0, -1)] + [c for c, _r in self.circles]
        return np.array(pts, float) if pts else np.zeros((0, 2))


@dataclass
class Sheet:
    paper: tuple[float, float]
    scale: float
    lines: list = field(default_factory=list)  # (points (N, 2), style): "visible" | "hidden" | "thin" | "border"
    arrows: list = field(default_factory=list)  # filled triangles (3, 2)
    texts: list = field(default_factory=list)  # (x, y, text, height, anchor "start"|"middle"|"end", angle deg)
    views: list = field(default_factory=list)


def scale_name(s: float) -> str:
    return f"{s:g}:1" if s >= 1 else f"1:{1 / s:g}"


def _frame(direction, up):
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    up = np.asarray(up, float)
    x = np.cross(up, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return d, x, y


def _centre(shape) -> np.ndarray:
    bb = shape.bounding_box()
    return np.array([(bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2, (bb.min.Z + bb.max.Z) / 2])


def project(shape, name: str, hidden: bool = True, tol: float = 0.05, centre=None, look=None) -> View:
    """One view of `shape`: its visible (and hidden) edges as 2D polylines, x to the right and y up,
    centred on `centre` (the shape's middle by default). `look` is (direction to the eye, up) for a
    view that isn't one of VIEWS."""
    d, x, y = _frame(*(look or VIEWS[name]))
    bb = shape.bounding_box()
    centre = _centre(shape) if centre is None else np.asarray(centre, float)
    far = centre + d * (bb.diagonal * 4 + 100)
    vis, hid = shape.project_to_viewport(tuple(far), tuple(y), tuple(centre))
    # the projection's own axes: find them from a known point (they are a right-handed frame on the view)
    visible, circles = [], []
    for e in vis:
        pts = _polyline(e, tol)
        visible.append(pts)
        if e.geom_type.name == "CIRCLE" and np.linalg.norm(pts[0] - pts[-1]) < 1e-6 and len(pts) > 3:
            c = pts[:-1].mean(axis=0)
            circles.append((c, float(np.linalg.norm(pts[0] - c))))
    hidden_lines = []
    if hidden:
        seen = np.vstack(visible) if visible else np.zeros((0, 2))
        for e in hid:
            pts = _polyline(e, tol)
            if not _covered(pts, visible):
                hidden_lines.append(pts)
    allpts = np.vstack(visible) if visible else np.zeros((1, 2))
    box = (float(allpts[:, 0].min()), float(allpts[:, 1].min()), float(allpts[:, 0].max()), float(allpts[:, 1].max()))
    return View(name, visible, hidden_lines, circles, box, frame=(centre, x, y))


SECTION_LETTERS = {"front": "A", "top": "B", "right": "C", "left": "D", "bottom": "E"}


def project_section(shape, name: str, tol: float = 0.05, offset: float = 0.0) -> View:
    """View `name` of `shape` cut square to the way it looks, through its middle or `offset` mm from
    it toward the eye: the part nearer the eye is taken away, and the cut faces are kept to hatch."""
    from build123d import Keep, Plane
    d, x, y = _frame(*VIEWS[name])
    centre = _centre(shape)
    at = centre + d * float(offset)
    return _section(shape, name, d, x, y, centre, at, SECTION_LETTERS[name], tol)


def plane_look(normal) -> tuple:
    """(direction to the eye, up) for looking square onto a plane with `normal` (from its side):
    up is world Z laid on the plane (world Y when the plane faces up or down)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    up = up - n * float(up @ n)
    return tuple(n), tuple(up / np.linalg.norm(up))


def project_section_along(shape, point, normal, letter: str = "A", tol: float = 0.05) -> View:
    """A section through any plane (a construction plane at an angle): looked at square onto the
    plane from its normal's side, that side taken away, the cut hatched. Named "section"."""
    look = plane_look(normal)
    d, x, y = _frame(*look)
    return _section(shape, "section", d, x, y, _centre(shape), np.asarray(point, float), letter, tol, look)


def _section(shape, name, d, x, y, centre, at, letter, tol, look=None) -> View:
    from build123d import Keep, Plane
    try:
        half = shape.split(Plane(origin=tuple(at), z_dir=tuple(d)), keep=Keep.BOTTOM)
    except Exception:
        half = None
    if half is None or not half.solids():
        raise ValueError("the section plane misses the part")
    v = project(half, name, hidden=False, tol=tol, centre=centre, look=look)
    size = max(shape.bounding_box().diagonal, 1.0)
    v.cut_faces = [f for f in half.faces()
                   if abs(float((np.asarray(tuple(f.center())) - at) @ d)) < 1e-6 * size
                   and f.geom_type.name == "PLANE"]
    if not v.cut_faces:
        raise ValueError("the section plane misses the part")
    v.cut_at = at
    if look is not None:  # at an angle: lined up with nothing, so the box of what it shows
        v.label, v.letter = f"Section {letter}–{letter}", letter
        return v
    corners = np.array([[px, py, pz] for px in (shape.bounding_box().min.X, shape.bounding_box().max.X)
                        for py in (shape.bounding_box().min.Y, shape.bounding_box().max.Y)
                        for pz in (shape.bounding_box().min.Z, shape.bounding_box().max.Z)])
    u, w = (corners - centre) @ x, (corners - centre) @ y  # the whole part's extent, so it lines up with the rest
    v.box = (float(u.min()), float(w.min()), float(u.max()), float(w.max()))
    v.label, v.letter = f"Section {letter}–{letter}", letter
    return v


def section_offset(shape, name: str, point, normal) -> float | None:
    """How far from the part's middle (toward view `name`'s eye) a plane through `point` with
    `normal` cuts it, or None when that plane isn't square to the way the view looks."""
    d = _frame(*VIEWS[name])[0]
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    if abs(abs(float(n @ d)) - 1) > 1e-6:
        return None
    return float((np.asarray(point, float) - _centre(shape)) @ d)


DETAIL_LETTERS = "FGHJKLMNPQRSTUVWXYZ"  # (after the sections' A to E; I and O are left out)


def clip_circle(poly, c, r: float) -> list[np.ndarray]:
    """The pieces of polyline `poly` inside the circle about c of radius r."""
    poly = np.asarray(poly, float)
    c = np.asarray(c, float)
    out, cur = [], []
    for a, b in zip(poly[:-1], poly[1:]):
        d = b - a
        f = a - c
        A, B, C = d @ d, 2 * f @ d, f @ f - r * r
        if A < 1e-18:
            continue
        disc = B * B - 4 * A * C
        if disc <= 0:
            if cur:
                out.append(np.array(cur))
                cur = []
            continue
        sq = math.sqrt(disc)
        t0, t1 = max((-B - sq) / (2 * A), 0.0), min((-B + sq) / (2 * A), 1.0)
        if t0 >= t1:
            if cur:
                out.append(np.array(cur))
                cur = []
            continue
        p0, p1 = a + d * t0, a + d * t1
        if cur and np.linalg.norm(np.asarray(cur[-1]) - p0) < 1e-9:
            cur.append(p1)
        else:
            if cur:
                out.append(np.array(cur))
            cur = [p0, p1]
        if t1 < 1.0:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return [p for p in out if len(p) > 1 and np.linalg.norm(p[-1] - p[0]) + len(p) > 2 + 1e-9]


def make_detail(parent: View, letter: str, at, r: float, zoom: float, hatching: list) -> View:
    """Detail `letter`: what view `parent` shows within r of model point `at`, to be drawn `zoom` times
    the sheet's scale."""
    c = parent.to_view(at)
    pieces = lambda lines: [q for p in lines for q in clip_circle(p, c, r)]
    circles = [(cc, rr) for cc, rr in parent.circles if np.linalg.norm(cc - c) + rr <= r + 1e-9]
    v = View(f"detail:{letter}", pieces(parent.visible), pieces(parent.hidden), circles,
             (float(c[0] - r), float(c[1] - r), float(c[0] + r), float(c[1] + r)), frame=parent.frame,
             label=f"Detail {letter} ({scale_name(zoom)})", zoom=float(zoom), parent=parent.name)
    v.thin = pieces(hatching)
    return v


def hatch(view: View, spacing: float) -> list[np.ndarray]:
    """45° lines `spacing` apart (model mm) across a section view's cut faces, in view coordinates."""
    from build123d import Edge
    if not view.cut_faces or view.frame is None:
        return []
    centre, x, y = view.frame
    along, across = (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)
    out = []
    for f in view.cut_faces:
        bb = f.bounding_box()
        mid = np.array([(bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2, (bb.min.Z + bb.max.Z) / 2])
        reach = bb.diagonal / 2 + spacing
        k0 = int(np.floor(float((mid - centre) @ across - reach) / spacing))
        k1 = int(np.ceil(float((mid - centre) @ across + reach) / spacing))
        if k1 - k0 > 2000:
            continue  # (far too fine to draw)
        base = mid - across * float((mid - centre) @ across)  # on the line through the centre, beside the face
        for k in range(k0, k1 + 1):
            p = base + across * (k * spacing)
            a, b = p - along * reach * 2, p + along * reach * 2
            try:
                piece = f & Edge.make_line(tuple(a), tuple(b))
            except Exception:
                continue
            for e in (piece.edges() if piece is not None else []):
                ends = np.array([tuple(e @ 0), tuple(e @ 1)])
                out.append(np.c_[(ends - centre) @ x, (ends - centre) @ y])
    return out


def cut_line(section: View, other: View, margin: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Where a section's cutting plane crosses another view (its two ends, in that view's
    coordinates, `margin` past the view's box) and which way the arrows point (the way the
    section looks); None when the plane is square to the screen of that view."""
    _cs, xs, ys = section.frame
    centre = section.cut_at if section.cut_at is not None else _cs
    ds = np.cross(xs, ys)  # toward the eye of the section view
    _c, xo, yo = other.frame
    do = np.cross(xo, yo)
    u = np.cross(ds, do)
    if np.linalg.norm(u) < 1e-9:
        return None
    u2 = np.array([u @ xo, u @ yo])
    u2 /= np.linalg.norm(u2)
    o = np.array([(centre - _c) @ xo, (centre - _c) @ yo])
    x0, y0, x1, y1 = other.box
    reach = max(abs(x0), abs(x1), abs(y0), abs(y1)) * 1.5 + margin
    ts = []
    for k in (0, 1):  # clip to the box grown by the margin
        lo, hi = (x0, x1) if k == 0 else (y0, y1)
        if abs(u2[k]) > 1e-12:
            ts += sorted([(lo - margin - o[k]) / u2[k], (hi + margin - o[k]) / u2[k]])
    t0 = max(ts[0::2]) if ts else -reach
    t1 = min(ts[1::2]) if ts else reach
    ends = np.array([o + u2 * t0, o + u2 * t1])
    look = -ds
    arrow = np.array([look @ xo, look @ yo])
    arrow = arrow / np.linalg.norm(arrow) if np.linalg.norm(arrow) > 1e-9 else np.array([0.0, 1.0])
    return ends, arrow


def _polyline(edge, tol) -> np.ndarray:
    if edge.geom_type.name == "LINE":
        ts = [0.0, 1.0]
    else:
        n = int(min(200, max(8, edge.length / max(tol * 10, 1e-3))))
        ts = np.linspace(0, 1, n + 1)
    return np.array([(p.X, p.Y) for p in (edge.position_at(t) for t in ts)], float)


def _covered(pts: np.ndarray, visible: list, tol: float = 1e-3) -> bool:
    """Whether a hidden line lies along visible lines all the way (an edge right behind another)."""
    samples = np.vstack([pts, (pts[:-1] + pts[1:]) / 2]) if len(pts) > 1 else pts
    for p in samples:
        if not any(_near_polyline(p, v, tol) for v in visible):
            return False
    return True


def _near_polyline(p, poly, tol) -> bool:
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
    return bool((np.linalg.norm(a + ab * t[:, None] - p, axis=1) <= tol).any())


def layout_views(names: list[str], third_angle: bool = True) -> dict[str, tuple[int, int]]:
    """Grid cells (column, row; row 0 at the bottom) for the views: front in the middle, top above it
    (third angle) or below (first angle), the side view beside it and the 3D view in a corner."""
    cells = {"front": (0, 0)}
    cells["top"] = (0, 1) if third_angle else (0, -1)
    cells["right"] = (1, 0) if third_angle else (-1, 0)
    cells["left"] = (-1, 0) if third_angle else (1, 0)
    cells["bottom"] = (0, -1) if third_angle else (0, 1)
    cells["iso"] = (1, 1) if third_angle else (1, -1)
    return {n: cells[n] for n in names}


def make_sheet(shape, names=("front", "top", "right", "iso"), paper: str = "A3", scale: float | None = None,
               hidden: bool = True, dimensions: bool = True, third_angle: bool = True, title: str = "",
               units: str = "mm", section: str | None = None, section_at: float = 0.0, details=(),
               dims=(), section_along=None, parts=None, marks=(), flat=None, threads=(), notes: str = "",
               centre_lines: bool = True) -> Sheet:
    """A drawing sheet of `shape` (None or empty: a blank sheet with its border and title block).
    `section` names one of the views (not the 3D one) to draw cut (through the part's middle, or
    `section_at` mm from it toward the eye) and hatched, with its cutting line on a neighbouring view.
    `section` "plane" with `section_along` (point, normal) cuts along any plane instead: that section
    is looked at square onto the plane, first in a column to the right.
    `details` are {"view", "at" (model point), "r" (mm), "zoom"}: that part of the view enlarged, in the
    column to the right. `dims` are hand-placed dimensions {"view", "a", "b", "at" (model points),
    "kind": "auto" | "h" | "v" | "aligned"}. `parts` (see parts_list) puts a parts list above the title
    block and a numbered balloon on the 3D view (or the first view) for each item. A dimension's "tol"
    adds a tolerance (see tolerance_text). `marks` are symbols placed by hand (see MARK_KINDS):
    {"view", "kind", "to" (model point it points at), "at" (model point it sits at), "text"}. `flat` (a
    sheet metal flat pattern, see sheet_metal.flat_pattern) adds the blank in the column on the right,
    its bend lines dashed with the way and angle of each, and its overall size. `threads` are the
    model's threads {"p", "u" (a point on its axis and the axis), "r", "words" (M6x1), "length" (mm, 0:
    all of the face), "external"}: a hole or rod with one is called out with it. `notes` (lines of text)
    go at the bottom left, numbered. `centre_lines`: chain lines across each round hole seen end on and
    along each seen from the side."""
    pw, ph = PAPERS[paper]
    note_lines = [t.strip() for t in (notes or "").splitlines() if t.strip()]
    table_h = PART_ROW * (len(parts) + 1) if parts else 0.0
    table_h = max(table_h, NOTE_ROW * (len(note_lines) + 1) + 4 - TITLE_H) if note_lines else table_h
    views = []
    if shape is not None:
        for n in names:
            if n == section and n != "iso":
                views.append(project_section(shape, n, offset=section_at))
            else:
                views.append(project(shape, n, hidden and n != "iso"))
    cells = layout_views([v.name for v in views], third_angle)
    aux = None
    if shape is not None and section == "plane" and section_along is not None:
        aux = project_section_along(shape, *section_along)
        views.append(aux)  # (laid out in the column on the right, below)
    flat_view = flat_pattern_view(flat) if flat is not None and flat.get("outline") else None
    if flat_view is not None:
        views.append(flat_view)
    found = []
    for k, dt in enumerate(details or ()):
        parent = next((v for v in views if v.name == dt.get("view")), None)
        if parent is None or parent.name == "iso" or k >= len(DETAIL_LETTERS):
            continue
        found.append((k, dt, parent))
    extra = len(found) + (aux is not None) + (flat_view is not None)
    if extra:  # their own column, right of the rest, from the top down
        right = max((c for c, _r in cells.values()), default=0) + 1
        top = max((r for _c, r in cells.values()), default=0)
    cols = sorted({c for c, _ in cells.values()} | ({right} if extra else set()))
    rows = sorted({r for _, r in cells.values()} | ({top - j for j in range(extra)} if extra else set()))
    sizes = {v.name: (v.box[2] - v.box[0], v.box[3] - v.box[1]) for v in views}
    det_cells = {}
    if aux is not None:
        sizes["section"] = (aux.box[2] - aux.box[0], aux.box[3] - aux.box[1])
        cells["section"] = (right, top)
    if flat_view is not None:
        sizes["flat"] = (flat_view.box[2] - flat_view.box[0], flat_view.box[3] - flat_view.box[1])
        cells["flat"] = (right, top - (aux is not None))
    for j, (k, dt, parent) in enumerate(found, start=(aux is not None) + (flat_view is not None)):
        r = max(float(dt.get("r", 5.0)), 1e-3)
        zoom = float(dt.get("zoom", 2.0))
        det_cells[k] = (right, top - j)
        sizes[f"detail:{DETAIL_LETTERS[k]}"] = (2 * r * zoom, 2 * r * zoom)
    all_cells = dict(cells)
    all_cells.update({f"detail:{DETAIL_LETTERS[k]}": det_cells[k] for k, _dt, _p in found})
    col_w = {c: max((sizes[n][0] for n, cell in all_cells.items() if cell[0] == c), default=0) for c in cols}
    row_h = {r: max((sizes[n][1] for n, cell in all_cells.items() if cell[1] == r), default=0) for r in rows}
    area_w, area_h = pw - 2 * MARGIN - 2 * GAP, ph - 2 * MARGIN - TITLE_H - table_h - 2 * GAP
    need_w = sum(col_w.values()) or 1.0
    need_h = sum(row_h.values()) or 1.0
    gaps_w, gaps_h = GAP * (len(cols) - 1), GAP * (len(rows) - 1)
    if scale is None:
        fits = [s for s in SCALES if need_w * s + gaps_w <= area_w and need_h * s + gaps_h <= area_h]
        scale = fits[0] if fits else SCALES[-1]
    sheet = Sheet((pw, ph), scale)
    # place: the grid's columns and rows side by side, centred in the drawing area
    total_w, total_h = need_w * scale + gaps_w, need_h * scale + gaps_h
    x = MARGIN + GAP + (area_w - total_w) / 2
    col_x = {}
    for c in cols:
        col_x[c] = x + col_w[c] * scale / 2
        x += col_w[c] * scale + GAP
    y = MARGIN + TITLE_H + table_h + GAP + (area_h - total_h) / 2
    row_y = {}
    for r in rows:
        row_y[r] = y + row_h[r] * scale / 2
        y += row_h[r] * scale + GAP
    for v in views:
        c, r = cells[v.name]
        v.mid = np.array([(v.box[0] + v.box[2]) / 2, (v.box[1] + v.box[3]) / 2])
        v.at = (col_x[c], row_y[r])
    for k, dt, parent in found:  # (after their views are placed: they are drawn on them)
        letter = DETAIL_LETTERS[k]
        r = max(float(dt.get("r", 5.0)), 1e-3)
        zoom = float(dt.get("zoom", 2.0))
        v = make_detail(parent, letter, dt["at"], r, zoom, hatch(parent, 3.0 / (scale * zoom)))
        v.mid = parent.to_view(dt["at"])
        v.at = (col_x[det_cells[k][0]], row_y[det_cells[k][1]])
        views.append(v)
        centre = parent.paper([v.mid], scale)[0]  # its circle and letter on the view it enlarges
        t = np.linspace(0, 2 * math.pi, 73)
        rp = r * scale
        sheet.lines.append((centre + rp * np.c_[np.cos(t), np.sin(t)], "thin"))
        sheet.texts.append((float(centre[0] - rp * 0.75 - 1.0), float(centre[1] + rp * 0.75 + 1.0), letter,
                            TEXT * 1.2, "end", 0.0))  # (up and left: hole sizes lead off up and right)
    holes = []
    if shape is not None and (dimensions or centre_lines):
        try:
            holes = find_holes(shape, threads)
        except Exception:  # (a shape OpenCascade can't query: no callouts, the plain Ø)
            holes = []
    for v in views:
        k = scale * v.zoom

        def place(pts, v=v):
            return v.paper(pts, scale)

        if centre_lines and v.name != "iso" and v.frame is not None and not v.cut_faces:
            _centre_lines(sheet, v, place, k, holes)

        sheet.lines += [(place(p), "visible") for p in v.visible]
        sheet.lines += [(place(p), "hidden") for p in v.hidden]
        sheet.lines += [(place(p), "thin") for p in v.thin]
        x0, y0 = place(np.array([[v.box[0], v.box[1]]]))[0]
        x1, y1 = place(np.array([[v.box[2], v.box[3]]]))[0]
        sheet.texts.append(((x0 + x1) / 2, y0 - (GAP * 0.75 if v.name == "iso" else GAP * 0.8),
                            v.label or NAMES.get(v.name, v.name), TEXT * 0.9, "middle", 0.0))
        if not v.parent:
            sheet.lines += [(place(p), "thin") for p in hatch(v, 3.0 / k)]
        if dimensions and v.name != "iso" and not v.parent:
            _overall(sheet, v, (x0, y0, x1, y1), scale, units)
            _holes(sheet, v, place, scale, units, holes, threads)
        elif dimensions and v.parent:
            _holes(sheet, v, place, k, units, holes, threads)
    if flat_view is not None:  # each bend's way and angle, beside its lines
        for a, b, up, angle in flat["bends"][1::2]:
            mid = flat_view.paper([(np.asarray(a, float) + np.asarray(b, float)) / 2], scale)[0]
            sheet.texts.append((float(mid[0]), float(mid[1]) + 1.0, f"{'UP' if up else 'DOWN'} {angle:g}°",
                                TEXT * 0.7, "middle", 0.0))
    sheet.views = views
    topo = []  # (made once, if a dimension refers to the model's corners or edges)

    def topology():
        if not topo:
            from . import refs
            topo.append(refs.Topology(shape) if shape is not None else None)
        return topo[0]

    for dm in dims or ():
        v = next((v for v in views if v.name == dm.get("view")), None)
        if v is not None and v.name != "iso":
            _hand_dimension(sheet, v, dm, scale, units, topology)
    for mk in marks or ():
        v = next((v for v in views if v.name == mk.get("view")), None)
        if v is not None and v.name != "iso" and mk.get("kind") in MARK_KINDS:
            _mark(sheet, v, mk, scale)
    cut = next((v for v in views if not v.parent and (v.cut_faces or v.label.startswith("Section"))), None)
    if cut is not None:
        _cut_line(sheet, cut, views, scale)
    if parts:
        _parts_table(sheet, parts)
        on = next((v for v in views if v.name == "iso"), None) or next((v for v in views if not v.parent), None)
        if on is not None:
            _balloons(sheet, on, parts, scale)
    if note_lines:
        _notes(sheet, note_lines)
    _border(sheet, title, units, third_angle)
    return sheet


def flat_pattern_view(flat: dict) -> View:
    """A sheet metal part's flat pattern as a view: its outline, and its bend lines (hidden: dashed)."""
    outline = [np.vstack([p, p[:1]]) for p in (np.asarray(q, float) for q in flat["outline"]) if len(p)]
    bends = [np.array([np.asarray(a, float)[:2], np.asarray(b, float)[:2]]) for a, b, _up, _ang in flat["bends"]]
    pts = np.concatenate(outline) if outline else np.zeros((1, 2))
    lo, hi = pts.min(0), pts.max(0)
    return View("flat", outline, bends, [], (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])),
                label="Flat pattern")


# -- parts lists
PART_ROW = 6.0  # mm: a row of the parts list
PART_COLS = [("ITEM", 12.0), ("NAME", 46.0), ("QTY", 12.0), ("MATERIAL", 28.0), ("MASS", 22.0)]  # (= TITLE_W)
BALLOON_R = 4.0


def parts_list(bodies: list[dict]) -> list[dict]:
    """Items for a parts list from the bodies drawn, each {"name", "material", "mass" (text), "solid"}:
    bodies of the same shape and size (by volume and area) and material are one item with a quantity
    (anything else a body gives, its first body's, is kept on the item).
    Returns [{"item", "name", "qty", "material", "mass" (each), "centres": [3D middle of each body],
    "solids": [each body]}]."""
    groups: dict[tuple, dict] = {}
    for b in bodies:
        s = b["solid"]
        key = (round(float(s.volume), 3), round(float(s.area), 2), b["material"])
        bb = s.bounding_box()
        centre = [(bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2, (bb.min.Z + bb.max.Z) / 2]
        if key in groups:
            groups[key]["qty"] += 1
            groups[key]["names"].append(b["name"])
            groups[key]["centres"].append(centre)
            groups[key]["solids"].append(s)
        else:
            groups[key] = {"name": b["name"], "names": [b["name"]], "qty": 1, "material": b["material"],
                           "mass": b["mass"], "centres": [centre], "solids": [s],
                           "more": {k: v for k, v in b.items() if k not in ("name", "material", "mass", "solid")}}
    out = []
    for k, g in enumerate(groups.values(), start=1):
        base = {n.rsplit(" ", 1)[0] if n.rsplit(" ", 1)[-1].isdigit() else n for n in g["names"]}
        name = base.pop() if g["qty"] > 1 and len(base) == 1 else g["name"]
        out.append({**g["more"], "item": k, "name": name, "qty": g["qty"], "material": g["material"],
                    "mass": g["mass"], "centres": g["centres"], "solids": g["solids"]})
    return out


def balloon_point(v: View, item: dict) -> np.ndarray:
    """Where an item's leader ends (3D): the middle of its first body's face that looks most toward
    the view (weighted by size), which is usually in sight; its middle when that can't be found."""
    try:
        eye = _eye(v)
        best = max(item["solids"][0].faces(),
                   key=lambda f: float(np.dot(np.asarray(tuple(f.normal_at(f.center())), float), eye))
                   * float(f.area) ** 0.25)
        return np.asarray(tuple(best.center()), float)
    except Exception:  # (a face without a normal there, no solids given)
        return np.asarray(item["centres"][0], float)


def _fit_text(text: str, width: float, size: float) -> str:
    """Shortened with … to about fit width mm at this text height."""
    most = max(int(width / (size * 0.6)), 1)
    return text if len(text) <= most else text[:max(most - 1, 1)] + "…"


def _parts_table(sheet: Sheet, parts: list[dict]):
    """The parts list: a header and a row an item, from the title block up, as wide as it."""
    pw, _ph = sheet.paper
    x0, y0 = pw - MARGIN - TITLE_W, MARGIN + TITLE_H
    rows = len(parts) + 1
    top = y0 + PART_ROW * rows
    sheet.lines.append((np.array([(x0, y0), (x0, top), (pw - MARGIN, top), (pw - MARGIN, y0)]), "border"))
    for r in range(1, rows):
        sheet.lines.append((np.array([(x0, y0 + PART_ROW * r), (pw - MARGIN, y0 + PART_ROW * r)]), "thin"))
    x = x0
    for _head, w in PART_COLS[:-1]:
        x += w
        sheet.lines.append((np.array([(x, y0), (x, top)]), "thin"))
    size = 2.8
    lines = [[h for h, _w in PART_COLS]] + [[str(p["item"]), p["name"], str(p["qty"]), p["material"], p["mass"]]
                                             for p in parts]
    for r, cells in enumerate(lines):  # (the header at the top, items below it in order)
        y = top - PART_ROW * (r + 1) + (PART_ROW - size) / 2 + 0.3
        x = x0
        for (head, w), text in zip(PART_COLS, cells):
            sheet.texts.append((x + 1.5, y, _fit_text(text, w - 3.0, size), size if r else 2.5, "start", 0.0))
            x += w


def _balloons(sheet: Sheet, v: View, parts: list[dict], scale: float):
    """A numbered circle for each item round view v, on a leader to the item's (first) body."""
    x0, y0 = v.paper(np.array([[v.box[0], v.box[1]]]), scale)[0]
    x1, y1 = v.paper(np.array([[v.box[2], v.box[3]]]), scale)[0]
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    rx, ry = (x1 - x0) / 2 + 10.0, (y1 - y0) / 2 + 10.0
    tips, angles = [], []
    for j, p in enumerate(parts):
        tip = v.paper([v.to_view(balloon_point(v, p))], scale)[0]
        d = tip - mid
        angles.append(math.atan2(d[1] / max(ry, 1e-9), d[0] / max(rx, 1e-9)) if np.linalg.norm(d) > 1e-6
                      else 2 * math.pi * j / len(parts))
        tips.append(tip)
    # not straight below (the view's name is there), then spread so neighbours don't overlap
    low, high = -5 * math.pi / 6, -math.pi / 6
    for j, a in enumerate(angles):
        a = math.atan2(math.sin(a), math.cos(a))
        if low < a < high:
            a = low if a < -math.pi / 2 else high
        angles[j] = a
    need = (2 * BALLOON_R + 2.0) / max(min(rx, ry), 1e-6)
    order = sorted(range(len(parts)), key=lambda j: angles[j])
    if len(order) * need < 2 * math.pi:
        for _ in range(50):
            moved = False
            for a, b in zip(order, order[1:] + order[:1]):
                gap = (angles[b] - angles[a]) % (2 * math.pi) if len(order) > 1 else 2 * math.pi
                if gap < need:
                    push = (need - gap) / 2
                    angles[a] -= push
                    angles[b] += push
                    moved = True
            if not moved:
                break
    t = np.linspace(0, 2 * math.pi, 37)
    for j, p in enumerate(parts):
        c = mid + np.array([rx * math.cos(angles[j]), ry * math.sin(angles[j])])
        sheet.lines.append((c + BALLOON_R * np.c_[np.cos(t), np.sin(t)], "thin"))
        tip = tips[j]
        d = tip - c
        n = float(np.linalg.norm(d))
        if n > BALLOON_R + 1e-6:
            u = d / n
            sheet.lines.append((np.array([c + u * BALLOON_R, tip]), "thin"))
            ring = tip + 0.7 * np.c_[np.cos(t[::4]), np.sin(t[::4])]  # a dot on the part: a fan of triangles
            sheet.arrows += [np.array([tip, ring[i], ring[i + 1]]) for i in range(len(ring) - 1)]
        sheet.texts.append((float(c[0]), float(c[1] - 1.2), str(p["item"]), 3.5, "middle", 0.0))


def _point_of(ref: dict | None, topology):
    """Where a dimension's end is on the model now: a corner ({"vertex": sig}) or a circle's centre
    ({"circle": edge sig}); None when it can't be found (or there is no reference)."""
    if not ref or topology() is None:
        return None
    from . import refs
    try:
        if "vertex" in ref:
            return np.asarray(tuple(refs.resolve_vertex(topology(), ref["vertex"])), float)
        if "circle" in ref:
            found = refs._circle(refs.resolve_edge(topology(), ref["circle"]))
            return None if found is None else np.asarray(found[0], float)
    except (refs.RefError, ValueError):
        return None
    return None


def _edge_of(sig: dict | None, topology):
    if not sig or topology() is None:
        return None
    from . import refs
    try:
        return refs.resolve_edge(topology(), sig)
    except (refs.RefError, ValueError):
        return None


def _hand_dimension(sheet: Sheet, v: View, dm: dict, scale: float, units: str, topology=lambda: None):
    """A dimension placed by hand on view v. A distance ("auto", "h", "v", "aligned") between two
    ends that follow the model's corners or circle centres they were put on (refs "ra", "rb"; model
    points "a", "b" as they were), its line through `at` (which moves with them): across, up, along
    a to b, or whichever of across or up is longer ("auto"). "radius" and "diameter" follow a circle
    (edge sig "edge"); "angle" is between two straight edges ("ea", "eb") as the view shows them.
    One whose model reference can't be found any more is drawn where it was, with a "?" (counted in
    v.dims_off); so is a reference-less one whose ends are no longer on corners of the view."""
    kind = dm.get("kind", "auto")
    if kind in ("radius", "diameter"):
        return _radius_dimension(sheet, v, dm, scale, units, topology, kind == "diameter")
    if kind == "angle":
        return _angle_dimension(sheet, v, dm, scale, topology)
    a3, b3, at3 = (np.asarray(dm[k], float) for k in ("a", "b", "at"))
    lost = False
    if dm.get("ra") or dm.get("rb"):
        pa, pb = _point_of(dm.get("ra"), topology), _point_of(dm.get("rb"), topology)
        lost = (dm.get("ra") and pa is None) or (dm.get("rb") and pb is None)
        shift = np.zeros(3)
        if pa is not None:
            shift += (pa - a3) / 2
            a3 = pa
        if pb is not None:
            shift += (pb - b3) / 2
            b3 = pb
        at3 = at3 + shift  # the line keeps its place beside the ends
    a2, b2, p2 = (v.to_view(q) for q in (a3, b3, at3))
    d = b2 - a2
    if kind == "auto":
        kind = "h" if abs(d[0]) >= abs(d[1]) else "v"
    if kind == "h":
        u = np.array([1.0, 0.0])
    elif kind == "v":
        u = np.array([0.0, 1.0])
    else:
        if np.linalg.norm(d) < 1e-9:
            return
        u = d / np.linalg.norm(d)
    length = abs(float(d @ u))
    if not (dm.get("ra") or dm.get("rb")):
        corners = v.corners()
        lost = any(not len(corners) or np.min(np.linalg.norm(corners - q, axis=1)) > 1e-3 for q in (a2, b2))
    v.dims_off += bool(lost)
    text = tolerance_text(_fmt(length, units), length, dm.get("tol"), units) + (" ?" if lost else "")
    a, b, p = v.paper([a2, b2, p2], scale)
    _aligned(sheet, a, b, p, u, text)


def _arrow(sheet: Sheet, tip, way, size: float = 2.5):
    """A filled arrowhead at `tip` pointing along unit `way`."""
    way = np.asarray(way, float)
    n = np.array([-way[1], way[0]])
    sheet.arrows.append(np.array([tip, tip - way * size + n * size * 0.3, tip - way * size - n * size * 0.3]))


def _radius_dimension(sheet: Sheet, v: View, dm: dict, scale: float, units: str, topology, diameter: bool):
    """R or Ø of a circle (or arc): a leader from its rim out to `at`, through the centre for Ø."""
    centre, r, at3 = np.asarray(dm["a"], float), float(dm["r"]), np.asarray(dm["at"], float)
    lost = False
    if dm.get("edge"):
        e = _edge_of(dm["edge"], topology)
        from . import refs
        found = refs._circle(e) if e is not None else None
        if found is None:
            lost = True
        else:
            at3 = at3 + (found[0] - centre)
            centre, r = np.asarray(found[0], float), float(found[2])
    v.dims_off += lost
    c2, p2 = v.to_view(centre), v.to_view(at3)
    w = p2 - c2
    w = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-9 else np.array([math.sqrt(0.5), math.sqrt(0.5)])
    rim, far = c2 + w * r, c2 - w * r
    C, RIM, FAR, AT = v.paper([c2, rim, far, p2], scale)
    out = RIM - C
    out = out / max(float(np.linalg.norm(out)), 1e-9)
    if float((AT - C) @ out) < float((RIM - C) @ out):  # (put inside the circle: from the centre out)
        AT = RIM + out * 6
    start = FAR if diameter else C
    side = 1.0 if AT[0] >= C[0] else -1.0
    shoulder = AT + np.array([side * 6.0, 0.0])
    sheet.lines.append((np.array([start, AT, shoulder]), "thin"))
    _arrow(sheet, RIM, out)
    if diameter:
        _arrow(sheet, FAR, -out)
    size = 2 * r if diameter else r
    text = tolerance_text(("Ø" if diameter else "R") + _fmt(size, units), size, dm.get("tol"), units)
    text += " ?" if lost else ""
    sheet.texts.append((float(shoulder[0]), float(shoulder[1] + 1.0), text, TEXT, "end" if side > 0 else "start", 0.0))


def _segment_2d(v: View, edge) -> tuple[np.ndarray, np.ndarray]:
    return v.to_view(tuple(edge @ 0)), v.to_view(tuple(edge @ 1))


def _angle_dimension(sheet: Sheet, v: View, dm: dict, scale: float, topology):
    """The angle between two straight edges as view v shows them: an arc about where their lines
    cross, through `at`, in the corner `at` is in."""
    ends = []
    lost = False
    for k in ("a", "b"):
        e = _edge_of(dm.get("e" + k), topology)
        if e is None:
            lost = True
            p, q = (np.asarray(x, float) for x in dm["l" + k])
            ends.append((v.to_view(p), v.to_view(q)))
        else:
            ends.append(_segment_2d(v, e))
    v.dims_off += lost
    (p1, q1), (p2, q2) = ends
    u1, u2 = q1 - p1, q2 - p2
    if np.linalg.norm(u1) < 1e-9 or np.linalg.norm(u2) < 1e-9:
        return
    u1, u2 = u1 / np.linalg.norm(u1), u2 / np.linalg.norm(u2)
    den = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(den) < 1e-9:
        return  # parallel in this view: no corner
    t = ((p2[0] - p1[0]) * u2[1] - (p2[1] - p1[1]) * u2[0]) / den
    x = p1 + u1 * t
    at = v.to_view(dm["at"])
    if lost is False and dm.get("x") is not None:  # the arc keeps its distance from the corner
        at = x + (at - v.to_view(dm["x"]))
    w = at - x
    best = None
    for r1 in (u1, -u1):
        for r2 in (u2, -u2):
            span = math.acos(max(-1.0, min(1.0, float(r1 @ r2))))
            a1, a2, aw = (math.atan2(q[1], q[0]) for q in (r1, r2, w))
            from_r1 = (aw - a1) % (2 * math.pi)
            ccw = (a2 - a1) % (2 * math.pi)
            inside = from_r1 <= ccw if ccw <= math.pi else from_r1 >= ccw
            if inside and (best is None or span < best[0]):
                best = (span, r1, r2)
    if best is None:
        return
    span, r1, r2 = best
    X, AT = v.paper([x, at], scale)
    radius = max(float(np.linalg.norm(AT - X)), 4.0)
    a1, a2 = math.atan2(r1[1], r1[0]), math.atan2(r2[1], r2[0])
    turn = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi  # the short way round
    ts = np.linspace(a1, a1 + turn, 33)
    arc = X + radius * np.c_[np.cos(ts), np.sin(ts)]
    sheet.lines.append((arc, "thin"))
    for (p, q), r in (((p1, q1), r1), ((p2, q2), r2)):  # extension lines out to the arc when it is past the edge
        P, Q = v.paper([p, q], scale)
        reach = max(float((P - X) @ r), float((Q - X) @ r))
        if reach < radius - 0.5:
            sheet.lines.append((np.array([X + r * (max(reach, 0.0) + 1.0), X + r * (radius + 1.5)]), "thin"))
    sgn = 1.0 if turn > 0 else -1.0
    _arrow(sheet, arc[0], -sgn * np.array([-math.sin(a1), math.cos(a1)]))
    _arrow(sheet, arc[-1], sgn * np.array([-math.sin(a1 + turn), math.cos(a1 + turn)]))
    mid = a1 + turn / 2
    tp = X + (radius + 2.5) * np.array([math.cos(mid), math.sin(mid)])
    text = f"{math.degrees(span):.4g}°" + (" ?" if lost else "")
    sheet.texts.append((float(tp[0]), float(tp[1] - TEXT / 2), text, TEXT, "middle", 0.0))


def line_crossing(v: View, ea, eb) -> np.ndarray | None:
    """Where two straight edges' lines cross in view v (view coordinates), or None if parallel there."""
    (p1, q1), (p2, q2) = _segment_2d(v, ea), _segment_2d(v, eb)
    u1, u2 = q1 - p1, q2 - p2
    den = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(den) < 1e-12:
        return None
    t = ((p2[0] - p1[0]) * u2[1] - (p2[1] - p1[1]) * u2[0]) / den
    return p1 + u1 * t


# -- picking what a dimension is put on (in the drawing window)
def _eye(v: View) -> np.ndarray:
    _c, x, y = v.frame
    return np.cross(x, y)


def pick_corner(shape, v: View, p2, reach: float) -> tuple[dict, np.ndarray] | None:
    """The model corner (or circle centre, for a circle seen face on) that shows at view point p2,
    within `reach` (view units); the one nearest the eye when several line up. (ref, model point)."""
    from . import refs
    topo = refs.Topology(shape)
    d = _eye(v)
    best = None
    for vx in topo.vertices:
        p = np.asarray(tuple(vx), float)
        gap = float(np.linalg.norm(v.to_view(p) - p2))
        if gap <= reach:
            key = (round(gap / max(reach, 1e-9), 3), -float(p @ d))
            if best is None or key < best[0]:
                best = (key, {"vertex": refs.vertex_signature(topo, vx)}, p)
    if best is not None:
        return best[1], best[2]
    for e in topo.edges:
        found = refs._circle(e)
        if found is None or abs(abs(float(found[1] @ d)) - 1) > 1e-6:
            continue
        gap = float(np.linalg.norm(v.to_view(found[0]) - p2))
        if gap <= reach and (best is None or gap < best[0]):
            best = (gap, {"circle": refs.edge_signature(topo, e)}, np.asarray(found[0], float))
    return None if best is None else (best[1], best[2])


def pick_edge(shape, v: View, p2, reach: float, kind: str):
    """The model edge seen at view point p2 (within `reach`): a "circle" (or arc) seen face on, or a
    "line" not seen end on; the one nearest the eye when several line up. (edge sig, edge) or None."""
    from . import refs
    topo = refs.Topology(shape)
    d = _eye(v)
    best = None
    for e in topo.edges:
        if kind == "circle":
            found = refs._circle(e)
            if found is None or abs(abs(float(found[1] @ d)) - 1) > 1e-6:
                continue
            gap = abs(float(np.linalg.norm(v.to_view(found[0]) - p2)) - found[2])
        else:
            if e.geom_type.name != "LINE":
                continue
            a, b = _segment_2d(v, e)
            ab = b - a
            if float(ab @ ab) < 1e-12:
                continue  # seen end on
            t = float(np.clip((p2 - a) @ ab / (ab @ ab), 0, 1))
            gap = float(np.linalg.norm(a + ab * t - p2))
        if gap <= reach:
            key = (round(gap / max(reach, 1e-9), 2), -float(np.asarray(tuple(e @ 0.5), float) @ d))
            if best is None or key < best[0]:
                best = (key, refs.edge_signature(topo, e), e)
    return None if best is None else (best[1], best[2])


def _aligned(sheet: Sheet, a, b, p, u, text: str):
    """A dimension measured along unit direction u (on the paper) between a and b, its line through p."""
    n = np.array([-u[1], u[0]])
    e1, e2 = a + n * float((p - a) @ n), b + n * float((p - b) @ n)
    for q, e in ((a, e1), (b, e2)):
        out = e - q
        k = float(np.linalg.norm(out))
        if k > 1e-9:
            sheet.lines.append((np.array([q + out / k * 1.0, e + out / k * 1.5]), "thin"))
    sheet.lines.append((np.array([e1, e2]), "thin"))
    length = float(np.linalg.norm(e2 - e1))
    if length > 1e-9:
        w = (e2 - e1) / length
        m = np.array([-w[1], w[0]])
        size = min(2.5, length / 3)
        for tip, way in ((e1, w), (e2, -w)):
            sheet.arrows.append(np.array([tip, tip + way * size + m * size * 0.3, tip + way * size - m * size * 0.3]))
    angle = math.degrees(math.atan2(u[1], u[0]))
    if angle > 90.0 + 1e-9 or angle <= -90.0 + 1e-9:  # (keep the text readable)
        angle = angle - 180.0 if angle > 0 else angle + 180.0
    up = np.array([-math.sin(math.radians(angle)), math.cos(math.radians(angle))])
    mid = (e1 + e2) / 2 + up * 1.0
    sheet.texts.append((float(mid[0]), float(mid[1]), text, TEXT, "middle", angle))


def view_at(sheet: Sheet, x: float, y: float, margin: float = 4.0) -> View | None:
    """The view whose box (grown by `margin` paper mm) holds paper point (x, y); the nearest middle wins."""
    best = None
    for v in sheet.views:
        if v.mid is None or v.name == "iso":
            continue
        (x0, y0), (x1, y1) = v.paper([(v.box[0], v.box[1]), (v.box[2], v.box[3])], sheet.scale)
        if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
            d = math.hypot(x - v.at[0], y - v.at[1])
            if best is None or d < best[0]:
                best = (d, v)
    return None if best is None else best[1]


def snap(sheet: Sheet, v: View, x: float, y: float, reach: float = 3.0) -> np.ndarray | None:
    """The corner of view v (view coordinates) within `reach` paper mm of paper point (x, y), or None."""
    corners = v.corners()
    if not len(corners):
        return None
    on_paper = v.paper(corners, sheet.scale)
    d = np.linalg.norm(on_paper - np.array([x, y]), axis=1)
    k = int(np.argmin(d))
    return corners[k] if d[k] <= reach else None


def _cut_line(sheet: Sheet, section: View, views: list, scale: float):
    """The cutting plane's line on a neighbouring view (for a plane at an angle, the view that sees it
    most nearly edge on), with arrows the way the section looks and its letter."""
    if section.name in SECTION_LETTERS:
        prefer = {"front": ("top", "right", "left"), "top": ("front", "right"), "right": ("front", "top"),
                  "left": ("front", "top"), "bottom": ("front", "right")}[section.name]
        other = next((v for n in prefer for v in views if v.name == n), None)
    else:
        n = np.cross(section.frame[1], section.frame[2])
        flat = [v for v in views if v.name in SECTION_LETTERS and v is not section]
        other = min(flat, key=lambda v: abs(float(n @ np.cross(v.frame[1], v.frame[2]))), default=None)
    if other is None:
        return
    found = cut_line(section, other, 6.0 / scale)
    if found is None:
        return
    ends, arrow = found
    mid = np.array([(other.box[0] + other.box[2]) / 2, (other.box[1] + other.box[3]) / 2])
    ends = (ends - mid) * scale + np.asarray(other.at)
    sheet.lines.append((ends, "cut"))
    letter = section.letter or SECTION_LETTERS.get(section.name, "A")
    along = (ends[1] - ends[0]) / max(float(np.linalg.norm(ends[1] - ends[0])), 1e-9)
    for end, out in ((ends[0], -along), (ends[1], along)):
        sheet.lines.append((np.array([end, end - out * 5]), "border"))  # the thick ends
        tip = end - out * 2.5 + arrow * 6
        base = end - out * 2.5
        sheet.lines.append((np.array([base, tip]), "thin"))
        n = np.array([-arrow[1], arrow[0]])
        sheet.arrows.append(np.array([tip, tip - arrow * 2.5 + n * 0.8, tip - arrow * 2.5 - n * 0.8]))
        sheet.texts.append((float(tip[0] + arrow[0] * 1.5), float(tip[1] + arrow[1] * 1.5 - TEXT / 2 * (arrow[1] < 0)),
                            letter, TEXT * 1.2, "middle", 0.0))


# -- tolerances and symbols
TOLERANCES = [("", "None"), ("sym", "± equal"), ("dev", "+ / − deviations"), ("limits", "Limits"), ("fit", "Fit (H7…)")]
MARK_KINDS = {"finish": "Surface finish", "datum": "Datum", "fcf": "Geometric tolerance"}
GDT = {  # geometric characteristics (ISO 1101 / ASME Y14.5) and their signs
    "straightness": ("Straightness", "⏤"), "flatness": ("Flatness", "⏥"), "circularity": ("Circularity", "○"),
    "cylindricity": ("Cylindricity", "⌭"), "line_profile": ("Profile of a line", "⌒"),
    "surface_profile": ("Profile of a surface", "⌓"), "parallelism": ("Parallelism", "∥"),
    "perpendicularity": ("Perpendicularity", "⊥"), "angularity": ("Angularity", "∠"),
    "position": ("Position", "⌖"), "concentricity": ("Concentricity", "◎"), "symmetry": ("Symmetry", "⌯"),
    "runout": ("Runout", "↗"), "total_runout": ("Total runout", "⌰"),
}


def parse_tolerance(kind: str, words: str) -> dict | None:
    """A dimension's tolerance from what was typed: "sym" 0.1; "dev" or "limits" +0.1 -0.05 (the
    upper deviation, then the lower); "fit" H7 (or H7/g6). None when there is none or it can't be read."""
    words = (words or "").strip()
    if not kind or not words:
        return None
    if kind == "fit":
        fit = words.replace(" ", "")
        ok = all(part[:1].isalpha() and part[1:].isdigit() for part in fit.split("/")) and len(fit) <= 9
        return {"type": "fit", "fit": fit} if ok else None
    nums = []
    for w in words.replace("±", " ").replace("/", " ").replace(",", " ").split():
        try:
            nums.append(float(w.replace("−", "-")))
        except ValueError:
            return None
    if not nums:
        return None
    if kind == "sym":
        return {"type": "sym", "up": abs(nums[0])}
    up = nums[0]
    down = nums[1] if len(nums) > 1 else -abs(up)
    if up < down:
        up, down = down, up
    return {"type": kind, "up": up, "down": down}


def tolerance_words(tol: dict | None) -> tuple[str, str]:
    """(kind, what to type) for a stored tolerance: the other way round from parse_tolerance."""
    if not tol:
        return "", ""
    if tol.get("type") == "fit":
        return "fit", tol.get("fit", "")
    if tol.get("type") == "sym":
        return "sym", f"{tol.get('up', 0):g}"
    return tol.get("type", "dev"), f"{tol.get('up', 0):+g} {tol.get('down', 0):+g}"


def tolerance_text(text: str, nominal: float, tol: dict | None, units: str) -> str:
    """A dimension's text with its tolerance: 25 ±0.1, 25 +0.1/−0.05, 25.1/24.95 (limits: the
    largest, then the smallest), Ø20 H7. Deviations are in the drawing's units, as typed."""
    if not tol:
        return text
    t = tol.get("type")
    if t == "fit":
        return f"{text} {tol.get('fit', '')}"
    up = float(tol.get("up", 0.0))
    k = 25.4 if units == "in" else 1.0  # (deviations are typed in the drawing's units)
    places = 4 if units == "in" else 3
    sign = lambda x: ("+" if x > 0 else "−" if x < 0 else "") + f"{round(abs(x), places):g}"
    if t == "sym":
        return f"{text} ±{round(abs(up), places):g}"
    down = float(tol.get("down", -up))
    if t == "limits":
        prefix = "".join(ch for ch in text if not (ch.isdigit() or ch in ".-"))  # (Ø, R)
        hi, lo = nominal / k + up, nominal / k + down
        return f"{prefix}{round(hi, places):g}/{round(lo, places):g}"
    return f"{text} {sign(up)}/{sign(down)}"


def _box(sheet: Sheet, x0: float, y0: float, x1: float, y1: float, style: str = "thin"):
    sheet.lines.append((np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]), style))


def text_width(text: str, size: float) -> float:
    return len(text) * size * 0.6


def _mark(sheet: Sheet, v: View, mk: dict, scale: float):
    """A symbol placed by hand on view v: a leader from the point it marks ("to") to where it sits ("at").
    "finish": the surface texture sign (material removed) with its value (Ra 1.6) over the bar;
    "datum": a filled triangle on the edge and the datum's letter in a square;
    "fcf": a feature control frame: the characteristic's sign, the tolerance, then the datums."""
    to2, at2 = v.to_view(np.asarray(mk["to"], float)), v.to_view(np.asarray(mk["at"], float))
    TO, AT = v.paper([to2, at2], scale)
    kind, text = mk["kind"], str(mk.get("text", "")).strip()
    h = TEXT
    if kind == "finish":
        # the sign: a short leg down to its point, a long leg up and right, a bar over the value
        leg = 1.4 * h
        tip = AT
        left = tip + np.array([-leg * 0.58, leg])
        right = tip + np.array([leg * 1.15, leg * 2.0])
        bar_end = right + np.array([max(text_width(text, h * 0.9), h * 2), 0.0])
        sheet.lines.append((np.array([left, tip, right, bar_end]), "visible"))
        sheet.lines.append((np.array([left, left + np.array([leg * 1.16, 0.0])]), "visible"))  # (material removed)
        if text:
            sheet.texts.append((float(right[0] + 0.6), float(right[1] + 0.8), text, h * 0.9, "start", 0.0))
        if np.linalg.norm(TO - AT) > 0.5:
            sheet.lines.append((np.array([TO, AT]), "thin"))
            way = (TO - AT) / np.linalg.norm(TO - AT)
            _arrow(sheet, TO, way)
        return
    if kind == "datum":
        letter = (text or "A")[:2].upper()
        side = h * 2.0
        way = AT - TO
        way = way / np.linalg.norm(way) if np.linalg.norm(way) > 1e-9 else np.array([0.0, 1.0])
        n = np.array([-way[1], way[0]])
        base = TO + way * side * 0.6  # the triangle stands on the edge, its point away from it
        sheet.arrows.append(np.array([TO + n * side * 0.45, TO - n * side * 0.45, base]))
        x0, y0 = AT[0] - side / 2, AT[1] - side / 2
        back = base - AT  # (the line meets the square's side)
        reach = max(abs(back[0]), abs(back[1]))
        if reach > side / 2:
            sheet.lines.append((np.array([base, AT + back * (side / 2 / reach)]), "thin"))
        _box(sheet, x0, y0, x0 + side, y0 + side)
        sheet.texts.append((float(AT[0]), float(AT[1] - h * 0.45), letter, h * 1.1, "middle", 0.0))
        return
    # a feature control frame: cells side by side, the first at AT
    char = mk.get("char", "flatness")
    sign = GDT.get(char, GDT["flatness"])[1]
    parts = text.replace("|", " ").split()
    tol_text = parts[0] if parts else "0.1"
    datums = [p.upper() for p in parts[1:]][:3]
    cells = [sign, tol_text] + datums
    hgt = h * 1.9
    x = float(AT[0])
    y0 = float(AT[1]) - hgt / 2
    for k, c in enumerate(cells):
        w = hgt if k == 0 or k >= 2 else max(text_width(c, h) + h, hgt * 1.4)
        _box(sheet, x, y0, x + w, y0 + hgt)
        sheet.texts.append((x + w / 2, y0 + (hgt - h) / 2, c, h * (1.15 if k == 0 else 1.0), "middle", 0.0))
        x += w
    if np.linalg.norm(TO - AT) > 0.5:
        start = np.array([float(AT[0]), float(AT[1])]) if TO[0] <= AT[0] else np.array([x, float(AT[1])])
        sheet.lines.append((np.array([start, TO]), "thin"))
        way = (TO - start) / max(float(np.linalg.norm(TO - start)), 1e-9)
        _arrow(sheet, TO, way)


def _fmt(mm: float, units: str) -> str:
    v = mm / 25.4 if units == "in" else mm
    return f"{round(v, 3 if units == 'in' else 2):g}"


def _dimension(sheet: Sheet, a, b, offset, text, horizontal: bool):
    """A linear dimension between paper points a and b, its line `offset` away (below for horizontal
    when negative, to the left for vertical when negative), with extension lines, arrows and text."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if horizontal:
        y = offset
        e1, e2 = np.array([a[0], y]), np.array([b[0], y])
        sheet.lines += [(np.array([a, e1 + (0, -1.5 if y < a[1] else 1.5)]), "thin"),
                        (np.array([b, e2 + (0, -1.5 if y < b[1] else 1.5)]), "thin")]
        sheet.texts.append(((e1[0] + e2[0]) / 2, y + 1.0, text, TEXT, "middle", 0.0))
    else:
        x = offset
        e1, e2 = np.array([x, a[1]]), np.array([x, b[1]])
        sheet.lines += [(np.array([a, e1 + (-1.5 if x < a[0] else 1.5, 0)]), "thin"),
                        (np.array([b, e2 + (-1.5 if x < b[0] else 1.5, 0)]), "thin")]
        sheet.texts.append((x - 1.0, (e1[1] + e2[1]) / 2, text, TEXT, "middle", 90.0))
    sheet.lines.append((np.array([e1, e2]), "thin"))
    d = e2 - e1
    length = float(np.linalg.norm(d))
    if length < 1e-9:
        return
    u = d / length
    n = np.array([-u[1], u[0]])
    size = min(2.5, length / 3)
    for tip, way in ((e1, u), (e2, -u)):
        sheet.arrows.append(np.array([tip, tip + way * size + n * size * 0.3, tip + way * size - n * size * 0.3]))


def _overall(sheet: Sheet, v: View, box, scale: float, units: str):
    x0, y0, x1, y1 = box
    w = (v.box[2] - v.box[0])
    h = (v.box[3] - v.box[1])
    if w > 1e-9:
        _dimension(sheet, (x0, y0), (x1, y0), y0 - 9, _fmt(w, units), True)
    if h > 1e-9:
        _dimension(sheet, (x0, y0), (x0, y1), x0 - 9, _fmt(h, units), False)


def _eye_of(v: View) -> np.ndarray | None:
    """The way the view looks along (toward the eye), None for a view without a frame."""
    if v.frame is None:
        return None
    _c, x, y = v.frame
    n = np.cross(np.asarray(x, float), np.asarray(y, float))
    return n / np.linalg.norm(n)


def _on_axis(c2, v: View, eye, p, u) -> bool:
    """Is view point c2 on the axis p, u, seen end on?"""
    if abs(float(np.asarray(u, float) @ eye)) < 0.999:
        return False
    return np.linalg.norm(v.to_view(p) - np.asarray(c2)) < 1e-3


def callout(hole: dict | None, thread: dict | None, d: float, units: str) -> list[str]:
    """How a hole (or rod) of Ø d reads on a drawing, a line each: its size and depth, then its
    counterbore or countersink; a thread's size first if it has one."""
    lines = []
    if thread is not None:
        length = float(thread.get("length") or 0.0)
        if thread.get("external"):
            lines.append(thread["words"] + (f" × {_fmt(length, units)}" if length > 0 else ""))
        elif hole is not None and hole["through"] and length <= 0:
            lines.append(f"{thread['words']} THRU")
        else:
            span = length if length > 0 else (hole["depth"] if hole is not None else 0.0)
            lines.append(thread["words"] + (f" DEEP {_fmt(span, units)}" if span > 0 else ""))
        if hole is None or hole["through"] and length <= 0:
            return lines
    if hole is None:
        return [f"Ø{_fmt(d, units)}"]
    lines.append(f"Ø{_fmt(d, units)} " + ("THRU" if hole["through"] else f"DEEP {_fmt(hole['depth'], units)}"))
    if hole.get("cb"):
        cd, depth = hole["cb"]
        lines.append(f"⌴ Ø{_fmt(cd, units)} DEEP {_fmt(depth, units)}")
    if hole.get("cs"):
        cd, angle = hole["cs"]
        lines.append(f"⌵ Ø{_fmt(cd, units)} × {angle:g}°")
    return lines


def _holes(sheet: Sheet, v: View, place, scale: float, units: str, holes=(), threads=()):
    """A callout for each kind of hole seen end on in the view (n× when there are several alike), on a
    leader from its bore: its size, depth, counterbore or countersink and thread (see callout); the
    other circles round the same axis (a counterbore's, a thread's) are part of it. A plain Ø for any
    other circle."""
    eye = _eye_of(v)
    on: dict[tuple, list] = {}
    plain = []
    for c, r in v.circles:
        key = None
        if eye is not None:
            hi = next((k for k, h in enumerate(holes) if _on_axis(c, v, eye, h["p"], h["u"])), None)
            ti = next((k for k, t in enumerate(threads) if _on_axis(c, v, eye, t["p"], t["u"])), None)
            key = ("hole", hi) if hi is not None else ("thread", ti) if ti is not None else None
        if key is None:
            plain.append((c, r))
        else:
            on.setdefault(key, []).append((c, r))
    kinds: dict[tuple, list] = {}
    for (what, k), circles in on.items():
        hole = holes[k] if what == "hole" else None
        anchor = circles[0][0]
        thread = threads[k] if what == "thread" else next(
            (t for t in threads if _on_axis(anchor, v, eye, t["p"], t["u"])), None)
        d = hole["d"] if hole is not None else 2 * min(r for _c, r in circles)
        bore = min(circles, key=lambda cr: abs(cr[1] - d / 2))
        kinds.setdefault(tuple(callout(hole, thread, d, units)), []).append(bore)
    for c, r in plain:
        kinds.setdefault((f"Ø{_fmt(2 * r, units)}",), []).append((c, r))
    x0, y0 = place(np.array([[v.box[0], v.box[1]]]))[0]
    x1, y1 = place(np.array([[v.box[2], v.box[3]]]))[0]
    # (the view itself and its overall sizes, below and to the left of it; then each callout)
    taken = [(min(x0, x1) - 13.0, min(y0, y1) - 13.0, max(x0, x1), max(y0, y1))]
    for lines, found in sorted(kinds.items(), key=lambda kv: kv[1][0][1]):
        (c, r) = found[0]
        c = place(np.array([c]))[0]
        r = r * scale
        count = f"{len(found)}× " if len(found) > 1 else ""
        texts = [(count if j == 0 else "") + t for j, t in enumerate(lines)]
        width = max(text_width(t, TEXT) for t in texts) + 1.0
        p0, p1, right, box = _leader_spot(c, r, width, len(texts), taken)
        taken.append(box)
        p2 = p1 + np.array([width if right else -width, 0.0])
        sheet.lines.append((np.array([p0, p1, p2]), "thin"))
        k = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        size = 2.0
        sheet.arrows.append(np.array([p0, p0 + k * size + np.array([-k[1], k[0]]) * size * 0.3,
                                      p0 + k * size - np.array([-k[1], k[0]]) * size * 0.3]))
        x = p1[0] + 0.5 if right else p1[0] - 0.5
        for j, text in enumerate(texts):  # (the first above the leader's shoulder, the rest below it)
            y = p1[1] + 1.0 if j == 0 else p1[1] - 1.0 - TEXT * 1.4 * j
            sheet.texts.append((x, y, text, TEXT, "start" if right else "end", 0.0))


def _leader_spot(c, r: float, width: float, n: int, taken: list):
    """Where a callout's leader goes from a circle (paper centre c, radius r): the first of four ways
    out (up right, up left, down right, down left) at growing lengths whose text (width, n lines) is
    clear of `taken` boxes. (p0 on the circle, p1 the shoulder, text to the right?, its box)."""
    def clear(b):
        return all(b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3] for t in taken)

    first = None
    for length in (8.0, 14.0, 20.0, 27.0, 35.0, 44.0, 55.0, 70.0):
        for deg in (45, 135, -45, -135):
            k = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
            p0 = c + k * r
            p1 = p0 + k * length
            right = k[0] > 0
            x0, x1 = (p1[0], p1[0] + width) if right else (p1[0] - width, p1[0])
            box = (x0, p1[1] - 1.0 - TEXT * 1.4 * (n - 1) - TEXT, x1, p1[1] + 1.0 + TEXT)
            spot = (p0, p1, right, box)
            first = first or spot
            if clear(box):
                return spot
    return first


CENTRE_PAST = 2.0  # how far a centre line runs past its hole (mm on the paper)


def _centre_lines(sheet: Sheet, v: View, place, scale: float, holes):
    """A cross of chain lines through each whole circle seen end on, and a chain line along each hole
    seen from the side."""
    for c, r in v.circles:
        if r * scale < 1.0:
            continue
        cc = place(np.array([c]))[0]
        reach = r * scale + CENTRE_PAST
        for way in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
            sheet.lines.append((np.array([cc - way * reach, cc + way * reach]), "centre"))
    eye = _eye_of(v)
    if eye is None:
        return
    seen = []
    for h in holes:
        u = np.asarray(h["u"], float)
        if abs(float(u @ eye)) > 1e-3:
            continue
        a, b = v.to_view(h["p"]), v.to_view(np.asarray(h["p"]) + u * h["span"])
        if any(np.linalg.norm(a - s) < 1e-6 and np.linalg.norm(b - t) < 1e-6 for s, t in seen):
            continue  # (one behind the other)
        seen.append((a, b))
        pa, pb = place(np.array([a, b]))
        way = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-9)
        sheet.lines.append((np.array([pa - way * CENTRE_PAST, pb + way * CENTRE_PAST]), "centre"))


NOTE_ROW = 5.0


def _notes(sheet: Sheet, lines: list[str]):
    """NOTES and the lines numbered, at the bottom left (left of the title block)."""
    x, y = MARGIN + 4.0, MARGIN + 4.0 + NOTE_ROW * len(lines)
    sheet.texts.append((x, y, "NOTES", TEXT, "start", 0.0))
    room = sheet.paper[0] - 2 * MARGIN - TITLE_W - 12.0
    for k, text in enumerate(lines, start=1):
        sheet.texts.append((x, y - NOTE_ROW * k, _fit_text(f"{k}. {text}", room, TEXT * 0.85), TEXT * 0.85,
                            "start", 0.0))


def _axis_extent(face, p, u) -> tuple[float, float, float, float]:
    """(t0, t1, rmin, rmax) of a face round the axis p, u: how far along it and out from it it goes."""
    pts = [np.array(tuple(x), float) for x in face.vertices()]
    for e in face.edges():
        pts += [np.array(tuple(e @ t), float) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    ts = [float((q - p) @ u) for q in pts]
    rs = [float(np.linalg.norm((q - p) - ((q - p) @ u) * u)) for q in pts]
    return min(ts), max(ts), min(rs), max(rs)


def find_holes(shape, threads=()) -> list[dict]:
    """The round holes in the model, from its faces: the concave round (and coned) faces round one axis
    make a hole. Each {"p" (the axis where the hole starts, on the surface), "u" (into the material),
    "span" (from there to its far end), "d", "through", "depth", "cb" (Ø, depth) or None, "cs" (Ø,
    angle) or None}."""
    from build123d import GeomType
    groups: list[dict] = []
    for f in shape.faces():
        if f.geom_type not in (GeomType.CYLINDER, GeomType.CONE):
            continue
        try:
            axis = f.axis_of_rotation
        except Exception:
            continue
        p = np.array(tuple(axis.position), float)
        u = np.array(tuple(axis.direction), float)
        u /= np.linalg.norm(u)
        mid = f.position_at(0.5, 0.5)
        m = np.array(tuple(mid), float)
        radial = (m - p) - ((m - p) @ u) * u
        if float(np.array(tuple(f.normal_at(mid)), float) @ radial) >= 0:
            continue  # (convex: a rod or boss, not a hole)
        g = next((g for g in groups if abs(abs(float(g["u"] @ u)) - 1) < 1e-6
                  and np.linalg.norm((p - g["p"]) - ((p - g["p"]) @ g["u"]) * g["u"]) < 1e-4), None)
        if g is None:
            g = {"p": p, "u": u, "faces": []}
            groups.append(g)
        t0, t1, r0, r1 = _axis_extent(f, g["p"], g["u"])
        g["faces"].append((f.geom_type == GeomType.CONE, t0, t1, r0, r1, float(f.area)))
    holes = []
    for g in groups:
        rounds = sorted((x for x in g["faces"] if not x[0]), key=lambda x: x[4])
        if not rounds:
            continue
        p, u = g["p"], g["u"]
        lo, hi = min(x[1] for x in g["faces"]), max(x[2] for x in g["faces"])
        eps = 1e-3 * max(1.0, hi - lo)

        def air(t):
            return not shape.is_inside(tuple(map(float, p + u * t)))
        open_lo, open_hi = air(lo - eps), air(hi + eps)
        if not (open_lo or open_hi):
            continue  # (a closed void, not a hole)
        r = rounds[0][4]
        bore = [x for x in rounds if abs(x[4] - r) < 1e-6]
        length = max(x[2] for x in bore) - min(x[1] for x in bore)
        tapped = any(abs(abs(float(np.asarray(t["u"], float) @ u)) - 1) < 1e-6 and np.linalg.norm(
            (np.asarray(t["p"], float) - p) - ((np.asarray(t["p"], float) - p) @ u) * u) < 1e-4 for t in threads)
        if not tapped and sum(x[5] for x in bore) < 0.98 * 2 * math.pi * r * length:
            continue  # (part of a round only: an inside fillet, a slot's end; a thread cuts into a whole one)
        wider = [x for x in g["faces"] if x[4] > r + 1e-6]
        # the end it starts from: the wider part's (a counterbore's or countersink's), else an open one
        start_lo = (min(x[1] for x in wider) - lo < hi - max(x[2] for x in wider)) if wider else open_lo
        if wider and not (open_lo if start_lo else open_hi):
            start_lo = not start_lo
        through = open_lo and open_hi
        cb = next(((2 * x[4], x[2] - x[1]) for x in sorted(wider, key=lambda x: x[4]) if not x[0]), None)
        cone = next((x for x in wider if x[0]), None)
        cs = None
        if cone is not None:
            half = math.degrees(math.atan2(cone[4] - cone[3], max(cone[2] - cone[1], 1e-9)))
            cs = (2 * cone[4], round(2 * half, 1))
        start = p + u * (lo if start_lo else hi)
        way = u if start_lo else -u
        holes.append({"p": start, "u": way, "span": hi - lo, "d": 2 * r, "through": through,
                      "depth": hi - lo, "cb": cb, "cs": cs})
    return holes


def _border(sheet: Sheet, title: str, units: str, third_angle: bool):
    pw, ph = sheet.paper
    m = MARGIN
    sheet.lines.append((np.array([(m, m), (pw - m, m), (pw - m, ph - m), (m, ph - m), (m, m)]), "border"))
    x0, y0 = pw - m - TITLE_W, m
    box = np.array([(x0, y0), (pw - m, y0), (pw - m, y0 + TITLE_H), (x0, y0 + TITLE_H), (x0, y0)])
    sheet.lines.append((box, "border"))
    sheet.lines.append((np.array([(x0, y0 + TITLE_H * 0.55), (pw - m, y0 + TITLE_H * 0.55)]), "thin"))
    for f in (0.35, 0.7):
        sheet.lines.append((np.array([(x0 + TITLE_W * f, y0), (x0 + TITLE_W * f, y0 + TITLE_H * 0.55)]), "thin"))
    sheet.texts.append((x0 + 3, y0 + TITLE_H * 0.55 + 4, title or "Untitled", 6.0, "start", 0.0))
    small = 2.5
    row1, row2 = y0 + TITLE_H * 0.55 - 5, y0 + 3
    cells = [("SCALE", scale_name(sheet.scale)), ("UNITS", units), ("DATE", datetime.date.today().isoformat())]
    for k, (head, value) in enumerate(cells):
        x = x0 + 2 + TITLE_W * (0, 0.35, 0.7)[k]
        sheet.texts.append((x, row1, head, small, "start", 0.0))
        sheet.texts.append((x, row2, value, 4.0, "start", 0.0))
    sheet.texts.append((x0 + TITLE_W - 2, y0 + TITLE_H - 4, "rCad · " + ("third angle" if third_angle else "first angle"),
                        small, "end", 0.0))


# -- output

STROKES = {"visible": (0.5, None), "hidden": (0.25, (3.0, 1.5)), "thin": (0.18, None), "border": (0.7, None),
           "cut": (0.25, (8.0, 1.5, 1.0, 1.5)), "centre": (0.18, (6.0, 1.5, 1.5, 1.5))}


def to_svg(sheet: Sheet) -> str:
    pw, ph = sheet.paper
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{pw:g}mm" height="{ph:g}mm" viewBox="0 0 {pw:g} {ph:g}">',
           f'<rect width="{pw:g}" height="{ph:g}" fill="white"/>',
           '<g fill="none" stroke="black" stroke-linecap="round" stroke-linejoin="round">']

    def pts(p):
        return " ".join(f"{x:.3f},{ph - y:.3f}" for x, y in p)

    for p, style in sheet.lines:
        width, dash = STROKES[style]
        extra = f' stroke-dasharray="{" ".join(f"{d:g}" for d in dash)}"' if dash else ""
        out.append(f'<polyline points="{pts(p)}" stroke-width="{width:g}"{extra}/>')
    out.append('</g><g fill="black" stroke="none">')
    for tri in sheet.arrows:
        out.append(f'<polygon points="{pts(tri)}"/>')
    out.append('</g><g font-family="DejaVu Sans, Arial, sans-serif" fill="black">')
    for x, y, text, size, anchor, angle in sheet.texts:
        rot = f' transform="rotate({-angle:g} {x:.3f} {ph - y:.3f})"' if angle else ""
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out.append(f'<text x="{x:.3f}" y="{ph - y:.3f}" font-size="{size:g}" text-anchor="{anchor}"{rot}>{safe}</text>')
    out.append("</g></svg>")
    return "\n".join(out)


def _fit(sheet: Sheet, width_px: float, height_px: float):
    pw, ph = sheet.paper
    k = min(width_px / pw, height_px / ph)
    return k, (width_px - pw * k) / 2, (height_px - ph * k) / 2


def paper_point(sheet: Sheet, width_px: float, height_px: float, px: float, py: float) -> tuple[float, float]:
    """Where pixel (px, py) of an area painted by `paint` is on the paper (mm, y up)."""
    k, ox, oy = _fit(sheet, width_px, height_px)
    return (px - ox) / k, sheet.paper[1] - (py - oy) / k


def pixel_point(sheet: Sheet, width_px: float, height_px: float, x: float, y: float) -> tuple[float, float]:
    k, ox, oy = _fit(sheet, width_px, height_px)
    return ox + x * k, oy + (sheet.paper[1] - y) * k


def paint(sheet: Sheet, painter, width_px: float, height_px: float, dark: bool = False):
    """Draw the sheet with a QPainter onto a width x height pixel area (kept in proportion, centred)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QBrush, QColor, QFont, QPen, QPolygonF
    pw, ph = sheet.paper
    k, ox, oy = _fit(sheet, width_px, height_px)

    def P(x, y):
        return QPointF(ox + x * k, oy + (ph - y) * k)

    painter.save()
    painter.setRenderHint(painter.RenderHint.Antialiasing, True)
    paper, ink = (QColor(255, 255, 255), QColor(0, 0, 0)) if not dark else (QColor(30, 32, 36), QColor(230, 230, 230))
    painter.fillRect(int(ox), int(oy), int(pw * k), int(ph * k), paper)
    for p, style in sheet.lines:
        width, dash = STROKES[style]
        pen = QPen(ink, max(width * k, 0.6))
        pen.setCapStyle(Qt.RoundCap)
        if dash:
            pen.setDashPattern([d / max(width, 1e-3) for d in dash])
        painter.setPen(pen)
        painter.drawPolyline(QPolygonF([P(x, y) for x, y in p]))
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(ink))
    for tri in sheet.arrows:
        painter.drawPolygon(QPolygonF([P(x, y) for x, y in tri]))
    painter.setPen(QPen(ink))
    for x, y, text, size, anchor, angle in sheet.texts:
        font = QFont("DejaVu Sans")
        font.setPixelSize(max(1, int(round(size * k))))
        painter.setFont(font)
        w = painter.fontMetrics().horizontalAdvance(text)
        dx = {"start": 0, "middle": -w / 2, "end": -w}[anchor]
        painter.save()
        painter.translate(P(x, y))
        painter.rotate(-angle)
        painter.drawText(QPointF(dx, 0), text)
        painter.restore()
    painter.restore()


def write(sheet: Sheet, path: str):
    """Save the sheet as SVG, PDF or DXF (by the file's extension)."""
    import os
    ext = os.path.splitext(path)[1].lower()
    tmp = path + ".tmp"
    if ext == ".svg":
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(to_svg(sheet))
    elif ext == ".pdf":
        _pdf(sheet, tmp)
    elif ext == ".dxf":
        _dxf(sheet, tmp)
    else:
        raise ValueError(f"can't write a drawing as {ext or 'that'} (SVG, PDF or DXF)")
    os.replace(tmp, path)


def _pdf(sheet: Sheet, path: str):
    from PySide6.QtCore import QMarginsF, QSizeF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter
    pw, ph = sheet.paper
    w = QPdfWriter(path)
    w.setResolution(600)
    w.setPageLayout(QPageLayout(QPageSize(QSizeF(pw, ph), QPageSize.Unit.Millimeter), QPageLayout.Orientation.Portrait,
                                QMarginsF(0, 0, 0, 0)))
    p = QPainter(w)
    try:
        paint(sheet, p, w.width(), w.height())
    finally:
        p.end()


def _dxf(sheet: Sheet, path: str):
    import ezdxf
    from ezdxf import units
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.MM
    layers = {"visible": ("Visible", 7, "CONTINUOUS"), "hidden": ("Hidden", 8, "DASHED"),
              "thin": ("Dimensions", 3, "CONTINUOUS"), "border": ("Border", 7, "CONTINUOUS"),
              "cut": ("Cutting plane", 1, "DASHDOT"), "centre": ("Centre lines", 4, "CENTER")}
    for name, color, ltype in layers.values():
        doc.layers.add(name, color=color, linetype=ltype)
    msp = doc.modelspace()
    for p, style in sheet.lines:
        msp.add_lwpolyline([tuple(map(float, q)) for q in p], dxfattribs={"layer": layers[style][0]})
    for tri in sheet.arrows:
        msp.add_solid([tuple(map(float, q)) for q in tri], dxfattribs={"layer": "Dimensions"})
    align = {"start": "BOTTOM_LEFT", "middle": "BOTTOM_CENTER", "end": "BOTTOM_RIGHT"}
    from ezdxf.enums import TextEntityAlignment
    for x, y, text, size, anchor, angle in sheet.texts:
        t = msp.add_text(text, height=size, rotation=angle, dxfattribs={"layer": "Dimensions"})
        t.set_placement((x, y), align=TextEntityAlignment[align[anchor]])
    doc.saveas(path)
