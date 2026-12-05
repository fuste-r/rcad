"""Picking on the graphics card, for big models: every shown triangle is drawn into an offscreen
buffer in a colour that is its number, and the buffer is read back once; then what is under the
pointer is a lookup there instead of a ray tested against every triangle. The buffer is drawn again
only when the view, the model or the hidden bodies change, so hovering over a still view costs
nothing but the lookup.

The hit itself is still worked out exactly: the triangles in the few pixels round the pointer are
tested against the ray, so where it hits (and whether a corner or edge is hidden) is as precise as
before. Small models, a section view (what it cuts away is looked through), and views without an
OpenGL context pick the old way (`ray_triangles` with numpy)."""
from __future__ import annotations

import numpy as np
from OpenGL import GL

from .camera import ray_triangles

MIN_TRIANGLES = 20000  # fewer than this: numpy is about as quick, so the old way
REACH = 1  # pixels round the pointer whose triangles are tested (a 3 x 3 square)


def id_colours(n: int) -> np.ndarray:
    """Per-vertex RGB (three vertices a triangle) that spell triangle number + 1 (0 is nothing)."""
    k = np.arange(1, n + 1, dtype=np.uint32)
    rgb = np.stack([k & 0xFF, (k >> 8) & 0xFF, (k >> 16) & 0xFF], axis=1).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(rgb, 3, axis=0))


def decode(pixels: np.ndarray) -> np.ndarray:
    """(h, w, 3) uint8 read back -> (h, w) triangle numbers, -1 where there is none."""
    p = pixels.astype(np.int32)
    return p[..., 0] + (p[..., 1] << 8) + (p[..., 2] << 16) - 1


class PickMap:
    """One view's triangle-number buffer (see the module notes)."""

    def __init__(self):
        self.key = None
        self.ids: np.ndarray | None = None  # (h, w) triangle numbers, row 0 at the top
        self.fbo = None
        self.renders = 0  # times drawn (for tests: not again while nothing changes)
        self.failed = ""  # why the card can't do it (then the old way, from then on)

    def usable(self, view) -> bool:
        return (not self.failed and view.use_gpu and view.section is None
                and len(view._tri) >= view.gpu_pick_min and view._gl_usable_now())

    def lookup(self, view, x: float, y: float) -> np.ndarray | None:
        """The triangle numbers in the pixels round view point (x, y): unique, none of them -1; None
        when the card can't be used (pick the old way)."""
        ids = self._ids(view)
        if ids is None:
            return None
        h, w = ids.shape
        c, r = int(np.floor(x)), int(np.floor(y))
        if not (0 <= c < w and 0 <= r < h):
            return np.zeros(0, int)
        patch = ids[max(r - REACH, 0):r + REACH + 1, max(c - REACH, 0):c + REACH + 1]
        found = np.unique(patch)
        return found[found >= 0]

    def _ids(self, view) -> np.ndarray | None:
        w, h = max(view.width(), 1), max(view.height(), 1)
        cam_view, proj = view.camera.matrices(w, h)
        key = (view.mesh_serial, w, h, cam_view.tobytes(), proj.tobytes(), tuple(sorted(view.hidden_bodies)))
        if key == self.key and self.ids is not None:
            return self.ids
        try:
            view.makeCurrent()
            try:
                self.ids = self._render(view, w, h, cam_view, proj)
            finally:
                view.doneCurrent()
        except Exception as e:  # (no framebuffers here, say): the old way from now on
            self.failed, self.ids, self.key = str(e) or type(e).__name__, None, None
            return None
        self.key = key
        self.renders += 1
        return self.ids

    def _render(self, view, w: int, h: int, cam_view, proj) -> np.ndarray:
        from PySide6.QtOpenGL import QOpenGLFramebufferObject
        gpu = view.gpu
        if not gpu.sync(view):
            raise RuntimeError(gpu.why or "no buffers on this card")
        if self.fbo is None or (self.fbo.width(), self.fbo.height()) != (w, h):
            self.fbo = QOpenGLFramebufferObject(w, h, QOpenGLFramebufferObject.Attachment.Depth)
        if not self.fbo.isValid() or not self.fbo.bind():
            raise RuntimeError("no offscreen buffer")
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)  # (the view's own drawing state is put back after)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        try:
            GL.glViewport(0, 0, w, h)
            GL.glUseProgram(0)
            for cap in (GL.GL_LIGHTING, GL.GL_BLEND, GL.GL_TEXTURE_2D, GL.GL_DITHER, GL.GL_MULTISAMPLE,
                        GL.GL_CLIP_PLANE0, GL.GL_CULL_FACE, GL.GL_POLYGON_OFFSET_FILL):
                GL.glDisable(cap)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LESS)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glShadeModel(GL.GL_FLAT)
            GL.glClearColor(0, 0, 0, 0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glLoadMatrixf(proj.T.astype(np.float32))
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glLoadMatrixf(cam_view.T.astype(np.float32))
            n = len(view._tri)
            held = gpu.arrays.get("pick_ids")
            colours = held[0] if held is not None and held[0] is not None and len(held[0]) == 3 * n else id_colours(n)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu.arrays["verts"][1])
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu._fill("pick_ids", colours))
            GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, None)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            if view._pick_tris is None:
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3 * n)
            else:
                gpu.draw_ids(view.pick_vertex_ids())
            GL.glDisableClientState(GL.GL_COLOR_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            raw = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        finally:
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glPopMatrix()
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glPopMatrix()
            GL.glPopAttrib()
            self.fbo.release()
        pixels = np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1]  # (row 0 at the top, as on screen)
        return decode(pixels)

    def ray(self, view, o, d, x: float, y: float):
        """(triangle, distance) of the nearest triangle round (x, y) that the ray o + t d hits exactly,
        or (None, None); False when the card can't be used."""
        found = self.lookup(view, x, y)
        if found is None:
            return False
        if not len(found):
            return None, None
        k, t = ray_triangles(np.asarray(o, float), np.asarray(d, float), view._tri[found])
        return (None, None) if k is None else (int(found[k]), t)

    def release(self):
        self.fbo = None
        self.key = self.ids = None
