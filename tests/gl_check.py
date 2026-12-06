"""Run by test_gl_buffers.py in a real (software) OpenGL context: draws a small model of two bodies
in each display style with the buffers and the old way, and prints what it found as JSON."""
import json
import os
import sys

from PySide6.QtGui import QImage, QSurfaceFormat
from PySide6.QtWidgets import QApplication


def pixels(img):
    import numpy as np
    img = img.convertToFormat(QImage.Format_RGB32)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), -1)[:, :img.width() * 4]
    return a.reshape(img.height(), img.width(), 4)[:, :, :3].astype(int)


def compare_picks(v):
    """Faces, model points and whether corners are hidden, picked on the card and the old way, over a
    grid of points (and again with a body hidden); also how often the card's buffer was drawn."""
    import numpy as np
    v.set_display("shaded")
    v.set_looks({}, set())
    v.camera.turn("pitch", 20)
    w, h = v.width(), v.height()
    xs, ys = np.meshgrid(np.linspace(5, w - 5, 41), np.linspace(5, h - 5, 31))
    grid = list(zip(xs.ravel(), ys.ravel()))
    out = {"faces_differ": 0, "points_off": 0.0, "hidden_differ": 0, "hits": 0}

    def picks():
        faces = [v.pick_face_hit(x, y) for x, y in grid]
        seen = [v._visible(p) for p in v.mesh.points]
        return faces, seen

    for hide in (set(), {1}):
        v.set_looks({}, hide)
        v.gpu_pick_min = 0
        before = v.pick_map.renders
        gpu = picks()
        out["renders_" + ("all" if not hide else "hidden")] = v.pick_map.renders - before
        v.gpu_pick_min = 10 ** 9
        cpu = picks()
        for (fa, ta), (fb, tb) in zip(gpu[0], cpu[0]):
            out["hits"] += fb is not None
            if fa != fb:
                out["faces_differ"] += 1
            elif ta is not None:
                out["points_off"] = max(out["points_off"], abs(ta - tb))
        out["hidden_differ"] += sum(a != b for a, b in zip(gpu[1], cpu[1]))
    out["failed"] = v.pick_map.failed
    v.set_looks({}, set())
    v.gpu_pick_min = 0
    v.camera.turn("yaw", 3)
    before = v.pick_map.renders
    v.pick_face_hit(w / 2, h / 2)
    v.pick_face_hit(w / 2 + 3, h / 2)
    out["renders_after_turn"] = v.pick_map.renders - before  # once for the new view, not per pick
    return out


def compare_edges(v):
    """Corners and edges picked on the card (EdgeMap) and the old way: on and beside every edge and
    corner, shaded and in wireframe, with a body hidden and with a section on; and faces picked
    through a section's cut."""
    import numpy as np
    w, h = v.width(), v.height()

    def spots():
        out = []
        for e in v.mesh.edges:
            q = v.camera.project(np.asarray(e.polyline, float), w, h)
            for k in range(0, max(len(q) - 1, 1), max((len(q) - 1) // 3, 1)):
                a, b = q[k], q[min(k + 1, len(q) - 1)]
                if np.isnan(a).any() or np.isnan(b).any():
                    continue
                m = (a + b) / 2
                d = b - a
                n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9)
                out += [tuple(m), tuple(m + 3 * n), tuple(m - 5 * n)]
        for s in v.camera.project(np.asarray(v.mesh.points, float), w, h):
            if not np.isnan(s).any():
                out += [tuple(s), tuple(s + (2.0, 1.0))]
        return [(x, y) for x, y in out if 0 <= x < w and 0 <= y < h]

    out = {"tried": 0, "found": 0, "differ": 0, "faces_differ": 0, "face_hits": 0}
    cases = [("shaded", set(), None), ("wireframe", set(), None), ("shaded", {1}, None),
             ("shaded", set(), {"origin": [20.0, 15.0, 5.0], "normal": [0.0, -1.0, 0.0]})]
    for style, hide, cut in cases:
        v.set_display(style)
        v.set_looks({}, hide)
        v.section = cut
        pts = spots()
        v.gpu_pick_min = 0
        card = [v.pick_corner_or_edge(x, y) for x, y in pts]
        v.gpu_pick_min = 10 ** 9
        old = [v.pick_corner_or_edge(x, y) for x, y in pts]
        out["tried"] += len(pts)
        out["found"] += sum(c != (None, None) for c in old)
        out["differ"] += sum(a != b for a, b in zip(card, old))
        out.setdefault("examples", []).extend([style, sorted(hide), cut is not None, [round(x), round(y)], a, b]
                                              for (x, y), a, b in zip(pts, card, old) if a != b)
        out["examples"] = out["examples"][:12]
        if cut is not None:  # faces through the cut
            xs, ys = np.meshgrid(np.linspace(5, w - 5, 31), np.linspace(5, h - 5, 23))
            grid = list(zip(xs.ravel(), ys.ravel()))
            v.gpu_pick_min = 0
            fa = [v.pick_face_hit(x, y)[0] for x, y in grid]
            v.gpu_pick_min = 10 ** 9
            fb = [v.pick_face_hit(x, y)[0] for x, y in grid]
            out["face_hits"] += sum(f is not None for f in fb)
            out["faces_differ"] += sum(a != b for a, b in zip(fa, fb))
    v.section = None
    v.set_looks({}, set())
    v.set_display("shaded")
    v.gpu_pick_min = 0
    out["failed"] = v.edge_map.failed
    return out


def main():
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication([])
    from rcad.app import MainWindow
    from rcad.kernel import Document, Feature
    from rcad.sketch import Sketch, standard_plane
    w = MainWindow()
    w.resize(900, 650)
    w.show()
    a, b = Sketch(standard_plane("XY")), Sketch(standard_plane("XY"))
    a.add_rect(0, 0, 40, 30)
    b.add_circle(b.add_point(70, 15), 12)
    w.doc = Document([Feature("sketch", sketch=a), Feature("extrude", sketch_ref=0, value=10),
                      Feature("sketch", sketch=b), Feature("extrude", sketch_ref=2, value=20, new_body=True)])
    w.rebuild()
    w.view.frame_all()
    v = w.view
    out = {}
    v.grabFramebuffer()
    out["ok"], out["why"] = v.gpu.ok, v.gpu.why
    first = v.gpu.uploads
    for _ in range(3):
        v.camera.turn("yaw", 5)
        v.grabFramebuffer()
    out["uploads_turning"] = v.gpu.uploads - first
    v.camera.turn("yaw", -15)
    v.sel_edges = {0, 3}
    v.hover_face = 1
    v.set_looks({1: {"color": [0.9, 0.2, 0.2], "alpha": 0.5}}, set())
    diffs = {}
    for style in ("shaded", "shaded_edges", "hidden_lines", "wireframe", "rendered"):
        v.set_display(style)
        v.use_gpu = True
        new = pixels(v.grabFramebuffer())
        v.use_gpu = False
        old = pixels(v.grabFramebuffer())
        d = abs(new - old).max(axis=2)
        diffs[style] = [int((d > 24).sum()), int(d.size)]
    v.use_gpu = True
    v.set_display("shaded_edges")
    v.set_looks({}, {1})  # the round body hidden: its edges aren't drawn
    hidden = pixels(v.grabFramebuffer())
    v.use_gpu = False
    hidden_old = pixels(v.grabFramebuffer())
    diffs["hidden body"] = [int((abs(hidden - hidden_old).max(axis=2) > 24).sum()), int(hidden.size // 3)]
    v.use_gpu = True
    before = v.gpu.uploads
    w.doc.rebuild(0)  # a new mesh: sent again
    w.refresh()
    v.grabFramebuffer()
    out["uploads_new_mesh"] = v.gpu.uploads - before
    out["picks"] = compare_picks(v)
    out["edge_picks"] = compare_edges(v)
    # a sketch being drawn: its curves, points and a preview, streamed in batches
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 40, 30)
    sk.add_circle(sk.add_point(20, 15), 6)
    sk.construction.add(("l", 0))
    w.doc = Document([Feature("sketch", sketch=sk)])
    w.rebuild()
    w.enter_sketch(0)
    v.camera.look_at_plane((20, 15, 0), (0, 0, 1), (1, 0, 0), 80)
    v.sketch_sel = {("c", 0), ("p", 1)}
    v.preview = [[(0, 0, 0), (20, 40, 0)]]
    before = v.gpu.streamed
    v.use_gpu = True
    new = pixels(v.grabFramebuffer())
    out["streamed"] = v.gpu.streamed - before
    v.use_gpu = False
    old = pixels(v.grabFramebuffer())
    diffs["sketch"] = [int((abs(new - old).max(axis=2) > 24).sum()), int(new.size // 3)]
    out["diffs"] = diffs
    print("RESULT " + json.dumps(out))
    w._worker.close()
    app.quit()


if __name__ == "__main__":
    main()
