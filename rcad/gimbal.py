"""Gimbals: handles on the model for the open Move or Tilt face tool. Arrows drag along X, Y or Z,
rings turn about an axis; each drag sets the tool's values in the settings bar (where they can be
typed too), so the model previews as it goes and ✓ keeps it.

The view asks `gimbal_source()` for what to show: {"center": world point, "handles": [{"key",
"kind": "arrow" | "ring", "dir" (arrow) or "axis" (ring), "color"}]}, or None."""
from __future__ import annotations

import math

import numpy as np
from OpenGL import GL

SIZE_PX = 90  # arrow length and ring radius on screen
PICK_PX = 8
RING_SEGMENTS = 64
ARROW_COLORS = {"x": (0.9, 0.25, 0.25), "y": (0.3, 0.8, 0.3), "z": (0.3, 0.5, 1.0)}
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _frame(axis):
    """Two unit vectors square to `axis` and to each other."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    helper = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def handle_points(view, spec, handle) -> np.ndarray:
    """World polyline of a handle: an arrow's shaft, or a ring."""
    c = np.asarray(spec["center"], float)
    size = SIZE_PX / view._px_per_world(c)
    if handle["kind"] == "arrow":
        d = np.asarray(handle["dir"], float)
        return np.array([c, c + d / np.linalg.norm(d) * size])
    u, v = _frame(handle["axis"])
    t = np.linspace(0, 2 * math.pi, RING_SEGMENTS + 1)
    r = size * handle.get("scale", 0.75)
    return c + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))


def _screen(view, pts) -> np.ndarray:
    return view.camera.project(np.asarray(pts, float), view.width(), view.height())


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = 0.0 if ab @ ab < 1e-12 else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def pick(view, x, y) -> str | None:
    """The key of the handle under screen point (x, y), or None. Arrows win over rings."""
    spec = view.gimbal_spec()
    if spec is None:
        return None
    p = np.array([x, y], float)
    best = None
    for h in sorted(spec["handles"], key=lambda h: h["kind"] != "arrow"):
        s = _screen(view, handle_points(view, spec, h))
        if np.isnan(s).any():
            continue
        d = min(_seg_dist(p, s[k], s[k + 1]) for k in range(len(s) - 1))
        if h["kind"] == "arrow":
            d = min(d, float(np.linalg.norm(p - s[-1])) - 4)  # the tip is easier to catch
        if d <= PICK_PX and (best is None or d < best[0]):
            best = (d, h["key"])
            if h["kind"] == "arrow":
                break
    return None if best is None else best[1]


def _along(view, c, d, x, y) -> float | None:
    """How far along the line through c in direction d (unit) the point nearest the pointer's ray
    is; None when the line runs along the ray."""
    o, r = (np.asarray(v, float) for v in view.camera.ray(x, y, view.width(), view.height()))
    r = r / np.linalg.norm(r)
    w0 = c - o
    b = float(d @ r)
    den = 1 - b * b
    if den < 1e-6:
        return None
    return float((b * (r @ w0) - d @ w0) / den)


def drag_amount(view, spec, key, start, now) -> float:
    """How far the drag from screen point `start` to `now` moves handle `key`: mm along an arrow,
    or degrees about a ring's axis (right-handed)."""
    h = next(h for h in spec["handles"] if h["key"] == key)
    c = np.asarray(spec["center"], float)
    sx, sy = start
    nx, ny = now
    if h["kind"] == "arrow":
        d = np.asarray(h["dir"], float)
        d = d / np.linalg.norm(d)
        t0, t1 = _along(view, c, d, sx, sy), _along(view, c, d, nx, ny)
        return 0.0 if t0 is None or t1 is None else t1 - t0
    axis = np.asarray(h["axis"], float)
    axis = axis / np.linalg.norm(axis)
    facing = float(axis @ np.asarray(view.camera.back, float))
    if abs(facing) < 0.2:  # the ring is seen edge on: sideways drags turn it
        return (nx - sx) * 0.5
    cx, cy = _screen(view, [c])[0]
    a0 = math.atan2(-(sy - cy), sx - cx)
    a1 = math.atan2(-(ny - cy), nx - cx)
    turn = math.degrees((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
    return turn if facing > 0 else -turn


def draw(view):
    spec = view.gimbal_spec()
    if spec is None:
        return
    active = view._gimbal_drag["key"] if view._gimbal_drag else None
    GL.glDisable(GL.GL_LIGHTING)
    GL.glDisable(GL.GL_DEPTH_TEST)
    from .gl_buffers import draw_strips
    gpu = view.gpu if getattr(view, "use_gpu", False) and view.gpu.ready() else None
    for h in spec["handles"]:
        pts = handle_points(view, spec, h)
        big = h["key"] == active
        GL.glLineWidth(4 if big else 2.5)
        draw_strips(gpu, [np.asarray(pts, float)], [tuple(h["color"])])
        if h["kind"] == "arrow":  # its tip
            GL.glPointSize(11 if big else 9)
            draw_strips(gpu, [np.asarray(pts[-1:], float)], [tuple(h["color"])], GL.GL_POINTS)
    GL.glPointSize(1)
    GL.glLineWidth(1)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glEnable(GL.GL_LIGHTING)


def body_handles() -> list[dict]:
    """Arrows along X, Y and Z and rings about them, for moving and turning bodies."""
    out = [{"key": k, "kind": "arrow", "dir": AXES[k], "color": ARROW_COLORS[k]} for k in "xyz"]
    out += [{"key": "r" + k, "kind": "ring", "axis": AXES[k], "color": ARROW_COLORS[k]} for k in "xyz"]
    return out


class GimbalMixin:
    """Mixed into MainWindow: the gimbal follows the open Move or Tilt face tool."""

    def _init_gimbal(self):
        self._gimbal = None  # {"feature", "kind": "move" | "tilt", "axis", "pivot"}
        self._gimbal_base = None
        self.view.gimbal_source = self.gimbal_spec
        self.view.gimbal_dragged.connect(self.on_gimbal_drag)

    def gimbal_for(self, f, kind: str, **extra):
        """Show the gimbal for the session just opened on step f ("move", "tilt", "slide", "component" or
        "joint")."""
        self._gimbal = {"feature": f, "kind": kind, "session": self._session, **extra}
        self.view.update()

    def gimbal_spec(self) -> dict | None:
        g = self._gimbal
        if (g is None or self._session is None or self._session is not g["session"]
                or not any(x is g["feature"] for x in self.doc.features)):
            return None
        f = g["feature"]
        if g["kind"] == "move":
            boxes = [s for s in f.ref_sigs if s.get("kind", "body") == "body" and "min" in s]
            if not boxes:
                return None
            mid = np.mean([(np.asarray(s["min"], float) + np.asarray(s["max"], float)) / 2 for s in boxes], axis=0)
            return {"center": mid + np.asarray(f.offset, float), "handles": body_handles()}
        if g["kind"] == "component":
            return {"center": np.asarray(g["middle"], float) + np.asarray(f.offset, float), "handles": body_handles()}
        if g["kind"] == "joint":
            if g.get("frame") is None:
                return None
            p, a = g["frame"]
            kind = (f.joint or {}).get("type", "fixed")
            centre = np.asarray(p, float) + np.asarray(a, float) * (f.value if kind in ("slider", "cylindrical") else 0.0)
            handles = []
            if kind in ("hinge", "cylindrical"):
                handles.append({"key": "jturn", "kind": "ring", "axis": tuple(a), "color": (1.0, 0.6, 0.15),
                                "scale": 0.6})
            if kind in ("slider", "cylindrical"):
                handles.append({"key": "jslide", "kind": "arrow", "dir": tuple(a), "color": (0.25, 0.6, 0.9)})
            return {"center": centre, "handles": handles} if handles else None
        if g["kind"] == "slide":
            u, v = g["frame"]
            return {"center": np.asarray(g["centre"], float) + u * f.offset[0] + v * f.offset[1],
                    "handles": [{"key": "su", "kind": "arrow", "dir": tuple(u), "color": (0.9, 0.45, 0.2)},
                                {"key": "sv", "kind": "arrow", "dir": tuple(v), "color": (0.25, 0.6, 0.9)}]}
        about_axis = f.datum_ref >= 0 and g.get("centre") is not None  # a construction axis: its point by the face
        if g["kind"] == "tilt" and (about_axis or f.edges):
            return {"center": np.asarray(g["centre"] if about_axis else f.edges[0], float),
                    "handles": [{"key": "tilt", "kind": "ring", "axis": g["axis"], "color": (1.0, 0.6, 0.15),
                                 "scale": 0.6}]}
        return None

    def on_gimbal_drag(self, key: str, amount: float, phase: str):
        """A handle dragged `amount` (mm or degrees) since it was picked up; phase "start", "move" or "end"."""
        bar = self.tool_bar
        if not bar.active:
            return
        if phase == "start":
            self._gimbal_base = bar.values()
            return
        base = self._gimbal_base
        if base is None or phase == "end":
            self._gimbal_base = None
            return
        if key in ("x", "y", "z"):
            step = self.unit.snap / 10 * self.unit.mm
            bar.set_values({key: base[key] + round(amount / step) * step})
        elif key.startswith("r") and key[1:] in AXES:
            axis = key[1:]
            start = base["angle"] if base.get("rot_axis") == axis else 0.0
            bar.set_values({"rot_axis": axis, "angle": _wrap(start + round(amount))})
        elif key in ("jturn", "jslide"):
            j = (self._gimbal["feature"].joint or {}) if self._gimbal else {}
            if key == "jturn":
                what, field, v = "angle", "angle", _wrap(base["angle"] + round(amount))
            else:
                step = self.unit.snap / 10 * self.unit.mm
                what, field, v = "value", "slide", base["slide"] + round(amount / step) * step
            lo, hi = j.get(f"lo_{what}"), j.get(f"hi_{what}")
            v = v if lo is None else max(lo, v)  # dragging stops at the joint's limits
            v = v if hi is None else min(hi, v)
            bar.set_values({field: v})
        elif key in ("su", "sv"):
            step = self.unit.snap / 10 * self.unit.mm
            bar.set_values({key[1]: base[key[1]] + round(amount / step) * step})
        elif key == "tilt":
            bar.set_values({"angle": max(-88.0, min(88.0, base["angle"] + round(amount * 2) / 2))})


def _wrap(deg: float) -> float:
    """An angle kept within ±360°."""
    return math.copysign(abs(deg) % 360, deg) if abs(deg) > 360 else deg
