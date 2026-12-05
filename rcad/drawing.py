"""2D drawings: the model's standard views (front, top, side and a 3D view) laid out on a sheet with
hidden lines dashed, overall dimensions, hole diameters, a border and a title block.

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
NAMES = {"front": "Front", "top": "Top", "right": "Right", "left": "Left", "bottom": "Bottom", "iso": "3D view"}


@dataclass
class View:
    name: str
    visible: list  # polylines [(N, 2) arrays] in model mm, centred on the view's middle
    hidden: list
    circles: list  # (centre (2,), radius) of whole visible circles (holes, bosses)
    box: tuple  # (x0, y0, x1, y1) of the visible lines
    at: tuple = (0.0, 0.0)  # where its middle is on the paper (mm)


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


def project(shape, name: str, hidden: bool = True, tol: float = 0.05) -> View:
    """One view of `shape`: its visible (and hidden) edges as 2D polylines, x to the right and y up."""
    d, x, y = _frame(*VIEWS[name])
    bb = shape.bounding_box()
    centre = np.array([(bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2, (bb.min.Z + bb.max.Z) / 2])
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
    return View(name, visible, hidden_lines, circles, box)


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
               units: str = "mm") -> Sheet:
    """A drawing sheet of `shape` (None or empty: a blank sheet with its border and title block)."""
    pw, ph = PAPERS[paper]
    views = [project(shape, n, hidden and n != "iso") for n in names] if shape is not None else []
    cells = layout_views([v.name for v in views], third_angle)
    cols = sorted({c for c, _ in cells.values()})
    rows = sorted({r for _, r in cells.values()})
    col_w = {c: max((v.box[2] - v.box[0] for v in views if cells[v.name][0] == c), default=0) for c in cols}
    row_h = {r: max((v.box[3] - v.box[1] for v in views if cells[v.name][1] == r), default=0) for r in rows}
    area_w, area_h = pw - 2 * MARGIN - 2 * GAP, ph - 2 * MARGIN - TITLE_H - 2 * GAP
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
    y = MARGIN + TITLE_H + GAP + (area_h - total_h) / 2
    row_y = {}
    for r in rows:
        row_y[r] = y + row_h[r] * scale / 2
        y += row_h[r] * scale + GAP
    for v in views:
        c, r = cells[v.name]
        mid = np.array([(v.box[0] + v.box[2]) / 2, (v.box[1] + v.box[3]) / 2])
        v.at = (col_x[c], row_y[r])

        def place(pts, v=v, mid=mid):
            return (pts - mid) * scale + np.asarray(v.at)

        sheet.lines += [(place(p), "visible") for p in v.visible]
        sheet.lines += [(place(p), "hidden") for p in v.hidden]
        x0, y0 = place(np.array([[v.box[0], v.box[1]]]))[0]
        x1, y1 = place(np.array([[v.box[2], v.box[3]]]))[0]
        sheet.texts.append(((x0 + x1) / 2, y0 - (GAP * 0.75 if v.name == "iso" else GAP * 0.8), NAMES[v.name],
                            TEXT * 0.9, "middle", 0.0))
        if dimensions and v.name != "iso":
            _overall(sheet, v, (x0, y0, x1, y1), scale, units)
            _holes(sheet, v, place, scale, units)
    sheet.views = views
    _border(sheet, title, units, third_angle)
    return sheet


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


def _holes(sheet: Sheet, v: View, place, scale: float, units: str):
    """Ø for each size of whole circle in the view (n× when there are several), on a leader from one of them."""
    sizes: dict[float, list] = {}
    for c, r in v.circles:
        sizes.setdefault(round(2 * r, 4), []).append(c)
    for d, centres in sorted(sizes.items()):
        c = place(np.array([centres[0]]))[0]
        r = d / 2 * scale
        k = np.array([math.cos(math.radians(45)), math.sin(math.radians(45))])
        p0 = c + k * r
        p1 = p0 + k * 8
        p2 = p1 + np.array([6.0, 0.0])
        sheet.lines.append((np.array([p0, p1, p2]), "thin"))
        size = 2.0
        sheet.arrows.append(np.array([p0, p0 + k * size + np.array([-k[1], k[0]]) * size * 0.3,
                                      p0 + k * size - np.array([-k[1], k[0]]) * size * 0.3]))
        count = f"{len(centres)}× " if len(centres) > 1 else ""
        sheet.texts.append((p1[0] + 0.5, p1[1] + 1.0, f"{count}Ø{_fmt(d, units)}", TEXT, "start", 0.0))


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

STROKES = {"visible": (0.5, None), "hidden": (0.25, (3.0, 1.5)), "thin": (0.18, None), "border": (0.7, None)}


def to_svg(sheet: Sheet) -> str:
    pw, ph = sheet.paper
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{pw:g}mm" height="{ph:g}mm" viewBox="0 0 {pw:g} {ph:g}">',
           f'<rect width="{pw:g}" height="{ph:g}" fill="white"/>',
           '<g fill="none" stroke="black" stroke-linecap="round" stroke-linejoin="round">']

    def pts(p):
        return " ".join(f"{x:.3f},{ph - y:.3f}" for x, y in p)

    for p, style in sheet.lines:
        width, dash = STROKES[style]
        extra = f' stroke-dasharray="{dash[0]:g} {dash[1]:g}"' if dash else ""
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


def paint(sheet: Sheet, painter, width_px: float, height_px: float, dark: bool = False):
    """Draw the sheet with a QPainter onto a width x height pixel area (kept in proportion, centred)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QBrush, QColor, QFont, QPen, QPolygonF
    pw, ph = sheet.paper
    k = min(width_px / pw, height_px / ph)
    ox, oy = (width_px - pw * k) / 2, (height_px - ph * k) / 2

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
            pen.setDashPattern([dash[0] / max(width, 1e-3), dash[1] / max(width, 1e-3)])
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
              "thin": ("Dimensions", 3, "CONTINUOUS"), "border": ("Border", 7, "CONTINUOUS")}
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
