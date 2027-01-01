"""The model on the graphics card: its triangles, normals, colours and edges are copied into buffers
once each time the model (or its looks) change, instead of being sent again for every frame, and
the edges are drawn a whole batch at a time rather than point by point. Bodies are lit per pixel by a
small shader that uses the same lights and materials as the fixed pipeline (so the Rendered style's
three lights, a section's clipping plane and two-sided lighting work as before).

Overlays that change from frame to frame (the sketch being drawn, previews) are gathered into a few
arrays with numpy and sent as a stream: one call for all of a kind, instead of one per point.

When the card or driver can't do buffers or shaders, `Buffers.ok` is False and the view draws the
way it did before (vertex arrays from memory)."""
from __future__ import annotations

import numpy as np
from OpenGL import GL

VERTEX = """#version 120
varying vec3 eye_normal;
varying vec3 eye_point;
void main() {
    vec4 eye = gl_ModelViewMatrix * gl_Vertex;
    eye_point = eye.xyz;
    eye_normal = gl_NormalMatrix * gl_Normal;
    gl_FrontColor = gl_Color;
    gl_BackColor = gl_Color;
    gl_ClipVertex = eye;
    gl_Position = gl_ProjectionMatrix * eye;
}
"""

FRAGMENT = """#version 120
varying vec3 eye_normal;
varying vec3 eye_point;
uniform int lights;
void main() {
    vec4 c = gl_Color;
    vec3 n = normalize(eye_normal);
    if (!gl_FrontFacing) n = -n;
    vec3 to_eye = normalize(-eye_point);
    vec3 rgb = gl_LightModel.ambient.rgb * c.rgb;
    for (int i = 0; i < 3; i++) {
        if (i >= lights) break;
        vec3 l = normalize(gl_LightSource[i].position.xyz);
        float d = max(dot(n, l), 0.0);
        rgb += c.rgb * (gl_LightSource[i].ambient.rgb + gl_LightSource[i].diffuse.rgb * d);
        if (d > 0.0) {
            vec3 h = normalize(l + to_eye);
            float s = pow(max(dot(n, h), 0.0), max(gl_FrontMaterial.shininess, 1.0));
            rgb += gl_FrontMaterial.specular.rgb * gl_LightSource[i].specular.rgb * s;
        }
    }
    gl_FragColor = vec4(rgb, c.a);
}
"""

KEEP_IDS = 24  # index lists kept on the card at once (selection and material groups come and go)


class Buffers:
    """One view's buffers. Every call needs the view's GL context current (inside paintGL)."""

    def __init__(self):
        self.ok: bool | None = None  # None until tried
        self.why = ""  # why not, when not
        self.program = 0
        self._lights = -1
        self.mesh_key = None
        self.arrays: dict[str, tuple[object, int]] = {}  # name -> (the array it holds, buffer)
        self.ids: dict[int, tuple[np.ndarray, int]] = {}  # id(index array) -> (array, buffer)
        self.edge_first = np.zeros(0, np.int32)  # first vertex of each edge's line strip
        self.edge_count = np.zeros(0, np.int32)
        self.uploads = 0  # buffers filled (for tests: what is sent again and what isn't)
        self.streamed = 0  # overlay arrays streamed

    # -- setting up
    def ready(self) -> bool:
        if self.ok is None:
            try:
                from OpenGL import contextdata
                contextdata.getContext()  # (raises when PyOpenGL has no context to draw with)
                self.program = _program(VERTEX, FRAGMENT)
                self._lights = GL.glGetUniformLocation(self.program, "lights")
                self.ok = True
            except Exception as e:  # (no shaders or buffers here: the old way)
                self.ok, self.why = False, str(e) or type(e).__name__
        return bool(self.ok)

    def _fill(self, name: str, array: np.ndarray, target=GL.GL_ARRAY_BUFFER) -> int:
        held = self.arrays.get(name)
        if held is not None and held[0] is array:
            return held[1]
        buf = held[1] if held is not None else int(GL.glGenBuffers(1))
        GL.glBindBuffer(target, buf)
        GL.glBufferData(target, array.nbytes, array, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(target, 0)
        self.arrays[name] = (array, buf)
        self.uploads += 1
        return buf

    def sync(self, view) -> bool:
        """The view's mesh, normals and edges on the card (sent again only when they change)."""
        if not self.ready():
            return False
        key = view.mesh_serial
        if key != self.mesh_key:
            self.release_ids()
            self.mesh_key = key
            edges = view.mesh.edges if view.mesh is not None else []
            pts = [np.asarray(e.polyline, np.float32) for e in edges]
            strips = np.ascontiguousarray(np.concatenate(pts) if pts else np.zeros((0, 3), np.float32))
            self._fill("edges", strips)
            self.edge_count = np.array([len(q) for q in pts], np.int32)
            self.edge_first = (np.concatenate([[0], np.cumsum(self.edge_count)[:-1]]).astype(np.int32)
                               if len(pts) else np.zeros(0, np.int32))
        self._fill("verts", view._verts)
        self._fill("norms", view._norms)
        return True

    # -- drawing
    def bind_mesh(self, colours: np.ndarray | None = None):
        """Vertex (and normal, and if given colour) arrays from the card."""
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.arrays["verts"][1])
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.arrays["norms"][1])
        GL.glNormalPointer(GL.GL_FLOAT, 0, None)
        if colours is not None:
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._fill("colours", colours))
            GL.glColorPointer(4, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def colours_off(self):
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)

    def unbind(self):
        for c in (GL.GL_COLOR_ARRAY, GL.GL_NORMAL_ARRAY, GL.GL_VERTEX_ARRAY):
            GL.glDisableClientState(c)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)

    def draw_ids(self, ids: np.ndarray):
        """Triangles by vertex ids (an index list kept on the card while it is in use)."""
        if not len(ids):
            return
        held = self.ids.get(id(ids))
        if held is None or held[0] is not ids:
            if len(self.ids) >= KEEP_IDS:
                self.release_ids()
            buf = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, ids.nbytes, ids, GL.GL_STATIC_DRAW)
            self.ids[id(ids)] = (ids, buf)
            self.uploads += 1
        else:
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, held[1])
        GL.glDrawElements(GL.GL_TRIANGLES, len(ids), GL.GL_UNSIGNED_INT, None)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)

    def draw_range(self, first: int, count: int):
        """Triangles first .. first + count of the vertex buffer (a face's)."""
        GL.glDrawArrays(GL.GL_TRIANGLES, first, count)

    def lit(self, on: bool, lights: int = 1):
        """The per-pixel lighting shader on (with that many lights) or off."""
        GL.glUseProgram(self.program if on else 0)
        if on:
            GL.glUniform1i(self._lights, lights)

    # -- edges
    def draw_edges(self, view, which=None):
        """All the edges (but the muted ones and those of hidden bodies), or just edges `which`, as lines in the current
        colour and width: one line strip per edge, all in one call."""
        if which is None:
            quiet = view.quiet_edges()
            which = [i for i in range(len(self.edge_first)) if i not in quiet]
            if view.hidden_bodies:
                edge_body = np.asarray(view.mesh.edge_body, int)
                which = [i for i in which if not (i < len(edge_body) and edge_body[i] in view.hidden_bodies)]
        which = np.array([i for i in which if 0 <= i < len(self.edge_first) and self.edge_count[i] > 1], int)
        if not len(which):
            return
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.arrays["edges"][1])
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glMultiDrawArrays(GL.GL_LINE_STRIP, np.ascontiguousarray(self.edge_first[which]),
                             np.ascontiguousarray(self.edge_count[which]), len(which))
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    # -- overlays (sent again each frame)
    def stream(self, name: str, array: np.ndarray) -> int:
        """`array` into buffer `name`, sent again each time (for what changes every frame)."""
        held = self.arrays.get(name)
        buf = held[1] if held is not None else int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, array.nbytes, array, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        self.arrays[name] = (None, buf)  # (never matches an array: always sent again)
        self.streamed += 1
        return buf

    # -- letting go
    def release_ids(self):
        if self.ids:
            GL.glDeleteBuffers(len(self.ids), [b for _a, b in self.ids.values()])
        self.ids = {}

    def release(self):
        """Give the card its memory back (the view is going, or its GL context is)."""
        try:
            self.release_ids()
            bufs = [b for _a, b in self.arrays.values()]
            if bufs:
                GL.glDeleteBuffers(len(bufs), bufs)
            if self.program:
                GL.glDeleteProgram(self.program)
        except Exception:
            pass
        self.__init__()


def _program(vertex: str, fragment: str) -> int:
    shaders = []
    for kind, src in ((GL.GL_VERTEX_SHADER, vertex), (GL.GL_FRAGMENT_SHADER, fragment)):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode(errors="replace"))
        shaders.append(s)
    p = GL.glCreateProgram()
    for s in shaders:
        GL.glAttachShader(p, s)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
    for s in shaders:
        GL.glDeleteShader(s)
    return int(p)


def draw_strips(buffers: Buffers | None, strips: list, colours, mode=GL.GL_LINE_STRIP):
    """Polylines (each an (N, 3) array) in one call, each in its colour (RGB, one per strip, or one per
    point when there are as many colours as points), from a
    streamed buffer when `buffers` can, else from memory. The line width and stipple are the caller's."""
    cols = np.asarray(colours, np.float32).reshape(-1, 3)
    per_point = len(cols) == sum(len(s) for s in strips) and len(cols) != len(strips)
    if not per_point:  # one colour a strip: (drop those too short to draw, with their colours)
        keep = [k for k, s in enumerate(strips) if len(s) > (0 if mode == GL.GL_POINTS else 1)]
        strips, cols = [strips[k] for k in keep], cols[keep]
    if not strips:
        return
    counts = np.array([len(s) for s in strips], np.int32)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
    verts = np.ascontiguousarray(np.concatenate(strips), dtype=np.float32)
    if not per_point:
        cols = np.repeat(cols, counts, axis=0)
    cols = np.ascontiguousarray(cols)
    gpu = buffers is not None and buffers.ok
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
    GL.glEnableClientState(GL.GL_COLOR_ARRAY)
    if gpu:
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffers.stream("overlay_verts", verts))
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffers.stream("overlay_colours", cols))
        GL.glColorPointer(3, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
    else:
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, verts)
        GL.glColorPointer(3, GL.GL_FLOAT, 0, cols)
    if mode == GL.GL_POINTS:
        GL.glDrawArrays(GL.GL_POINTS, 0, len(verts))
    else:
        GL.glMultiDrawArrays(mode, first, counts, len(strips))
    GL.glDisableClientState(GL.GL_COLOR_ARRAY)
    GL.glDisableClientState(GL.GL_VERTEX_ARRAY)


def plane_points(plane, uv) -> np.ndarray:
    """Sketch-plane (u, v) points -> world points, all at once."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    o, x, y = (np.asarray(t, float) for t in (plane.origin, plane.xdir, plane.ydir))
    return o + np.outer(uv[:, 0], x) + np.outer(uv[:, 1], y)
