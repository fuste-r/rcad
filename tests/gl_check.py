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
