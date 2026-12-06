"""The model drawn from buffers on the graphics card (gl_buffers): it looks the same as drawing it
the old way, the buffers aren't sent again while only the view turns, the sketch overlay is streamed
in batches and looks the same, and without OpenGL the view falls back to the old way."""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_without_a_gl_context_the_buffers_say_no(monkeypatch):
    from OpenGL import contextdata, error
    from rcad.gl_buffers import Buffers

    def none(*_a):
        raise error.Error("Attempt to retrieve context when no valid context")

    monkeypatch.setattr(contextdata, "getContext", none)  # (whatever earlier tests left current)
    b = Buffers()
    assert b.ready() is False and b.ok is False and b.why
    b.release()  # (nothing to give back)
    assert b.ok is None


@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="needs xvfb-run for an OpenGL context")
def test_buffers_draw_what_the_old_way_drew():
    env = dict(os.environ, PYOPENGL_PLATFORM="glx", LIBGL_ALWAYS_SOFTWARE="1", QT_XCB_GL_INTEGRATION="xcb_glx",
               QT_QPA_PLATFORM="xcb")
    env.pop("RCAD_NO_GPU_BUFFERS", None)
    run = subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1200x800x24", sys.executable,
                          os.path.join(HERE, "gl_check.py")], env=env, capture_output=True, text=True, timeout=300,
                         cwd=os.path.dirname(HERE))
    line = next((x for x in run.stdout.splitlines() if x.startswith("RESULT ")), None)
    if line is None and "GLX" in run.stderr + run.stdout and "error" in (run.stderr + run.stdout).lower():
        pytest.skip("no working GLX here")
    assert line is not None, run.stdout[-2000:] + run.stderr[-2000:]
    got = json.loads(line[7:])
    assert got["ok"], got["why"]
    assert got["uploads_turning"] == 0  # turning the view sends nothing again
    assert got["uploads_new_mesh"] >= 3  # a new model: vertices, normals, edges
    assert got["streamed"] >= 4  # the sketch's curves, points and preview went as streamed batches
    picks = got["picks"]  # picking on the card finds what the old way finds
    assert not picks["failed"], picks["failed"]
    assert picks["hits"] > 100 and picks["faces_differ"] <= 3 and picks["points_off"] < 1e-6
    assert picks["hidden_differ"] == 0
    assert picks["renders_all"] == 1 and picks["renders_hidden"] == 1 and picks["renders_after_turn"] == 1
    edges = got["edge_picks"]  # corners and edges (and faces through a section) the same on the card
    assert not edges["failed"], edges["failed"]
    assert edges["tried"] > 300 and edges["found"] > 150, edges
    assert edges["differ"] <= edges["tried"] // 100, edges
    assert edges["face_hits"] > 20 and edges["faces_differ"] <= 1, edges
    for style, (off, total) in got["diffs"].items():
        # (lit per pixel, not per corner: a few pixels of highlight shift on shaded faces)
        assert off <= total * 0.001, (style, off)


def test_triangle_numbers_survive_the_trip_through_colours():
    import numpy as np
    from rcad.gpu_pick import decode, id_colours
    n = 70000  # past 65536: the third byte is used
    rgb = id_colours(n)
    assert rgb.shape == (3 * n, 3) and rgb.dtype == np.uint8
    one_per_triangle = rgb[::3].reshape(1, n, 3)
    assert (decode(one_per_triangle)[0] == np.arange(n)).all()
    assert decode(np.zeros((2, 2, 3), np.uint8)).max() == -1  # nothing there


def test_without_a_gl_context_picking_is_done_the_old_way(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from build123d import Box
    from rcad.kernel import build_mesh
    from rcad.viewport import Viewport
    v = Viewport()
    v.resize(400, 300)
    v.set_mesh(build_mesh(Box(10, 10, 10)))
    v.frame_all()
    v.gpu_pick_min = 0  # (it would be used even for this small box)
    assert not v.pick_map.usable(v)
    face, t = v.pick_face_hit(200, 150)
    assert face is not None and t > 0 and v.pick_map.renders == 0
