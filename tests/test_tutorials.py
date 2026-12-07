"""The tutorials of rCad's major features (Tools → 🎓 Tutorials…): each starts from its own project,
names ribbon buttons that exist and lights them up, and each one can be done to the end, step by step,
with the tools its steps name. The list ticks those finished, and the last card offers the next."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rcad import tutorial
from rcad.sketch import Constraint


@pytest.fixture
def w(monkeypatch):
    QApplication.instance() or QApplication([])
    for name in ("warning", "information"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    tutorial._settings().remove("tutorials_done")  # (none finished yet, whatever ran before)
    from rcad.app import MainWindow
    win = MainWindow()
    win.view.resize(1000, 700)
    return win


def advance(w):
    k = w.tutorial_step
    assert w.check_tutorial(), f"{w.tutorial.key}: step {k + 1} ({w.tutorial.steps[k].title}) not done"
    w.tutorial_go(k + 1)


def not_yet(w):
    k = w.tutorial_step
    assert not w.check_tutorial(), f"{w.tutorial.key}: step {k + 1} ({w.tutorial.steps[k].title}) done too soon"


def keep(w, **fields):
    """Type into the open settings bar and ✓."""
    assert w.tool_bar.active, "no settings bar open"
    for key, text in fields.items():
        w.tool_bar.fields[key].setText(str(text))
    w.tool_bar.finish()


def faces(w, test):
    m = w.doc.mesh
    return [i for i, f in enumerate(m.faces) if test(f)]


def round_faces(w, near=None):
    """The curved faces (a hole's wall, a pin's side), nearest `near` (x, y) first."""
    m = w.doc.mesh
    found = [i for i, f in enumerate(m.faces) if f.normal is None]
    if near is not None:
        found.sort(key=lambda i: np.hypot(m.faces[i].center[0] - near[0], m.faces[i].center[1] - near[1]))
    return found


def rim(w, at, z=10.0, r=3.2):
    """The round top edge of the hole at (x, y) (its top at z, radius r)."""
    m = w.doc.mesh  # (the plate's top: 10 mm, below any screw head)
    return min((i for i, e in enumerate(m.edges) if abs(e.mid[2] - z) < 1e-6),
               key=lambda i: abs(np.hypot(m.edges[i].mid[0] - at[0], m.edges[i].mid[1] - at[1]) - r))


def top(w):
    zs = [f.center[2] for f in w.doc.mesh.faces if f.normal is not None and f.normal[2] > 0.9]
    return faces(w, lambda f: f.normal is not None and f.normal[2] > 0.9 and abs(f.center[2] - max(zs)) < 1e-6)[0]


def select(w, faces=(), edges=()):
    w._clear_model_selection()
    w.view.sel_faces, w.view.sel_edges = set(faces), set(edges)


def finish(w):
    assert w.tutorial_card.title.text() == "Well done"
    assert w.tutorial.key in tutorial.finished()


def test_every_tutorial_starts_and_names_real_buttons(w):
    keys = [t.key for t in tutorial.TUTORIALS]
    assert len(keys) == len(set(keys)) >= 10 and keys[0] == "first"
    for t in tutorial.TUTORIALS:
        assert t.title and t.blurb and t.outro and len(t.steps) >= 2
        assert w.start_tutorial(t.key) and w.tutorial is t and w.tutorial_step == 0
        assert not w.doc.errors, t.key
        assert all(w.features.item(k).text().find("unsolved") < 0 for k in range(w.features.count())), t.key
        assert t.title in w.tutorial_card.count.text() and "step 1 of" in w.tutorial_card.count.text()
        for s in t.steps:
            assert s.title and s.text, t.key
            if s.where:
                page, tab, name = s.where.split("/", 2)
                assert w.ribbon.find_button(page, tab, name) is not None, (t.key, s.where)
        w.stop_tutorial()


def test_a_step_lights_up_its_button_and_opens_its_tab(w):
    w.start_tutorial("holes")
    assert w.mode == "model" and w.ribbon.current_tab() == "Modify"
    b = w.ribbon.find_button("model", "Modify", "Hole")
    assert b.property("hint") is True
    w.ribbon.show_tab("Create")  # (the user's own tab choice isn't fought)
    w.check_tutorial()
    assert w.ribbon.current_tab() == "Create" and b.property("hint") is True
    w.tutorial_go(1)
    assert b.property("hint") is False and w.ribbon.find_button("model", "Modify", "Pattern").property("hint")
    w.stop_tutorial()
    assert not w.ribbon.find_button("model", "Modify", "Pattern").property("hint")
    # a step without a tip hides the tip line, one with it shows it
    w.start_tutorial("first")
    assert not w.tutorial_card.tip.isHidden() and w.tutorial_card.tip.text()


def test_the_list_ticks_finished_ones_and_starts_the_picked(w):
    picker = w.open_tutorials()
    assert picker.list.count() == len(tutorial.TUTORIALS)
    assert not any(picker.list.item(k).text().startswith("✓") for k in range(picker.list.count()))
    tutorial.mark_finished("first")
    picker.fill()
    assert picker.list.item(0).text().startswith("✓") and picker.list.currentRow() == 1  # the first not done
    picker.list.setCurrentRow(3)
    picker._start()
    assert w.tutorial_running and w.tutorial is tutorial.TUTORIALS[3] and picker.isHidden()
    assert tutorial.next_after("first").key == tutorial.TUTORIALS[1].key


def test_the_last_card_offers_the_next_tutorial(w):
    w.start_tutorial("script")
    w.tutorial_go(len(w.tutorial.steps))
    finish(w)
    assert not w.tutorial_card.then.isHidden() and tutorial.next_after("script").title in w.tutorial_card.then.text()
    w.tutorial_card.then.click()
    assert w.tutorial is tutorial.next_after("script") and w.tutorial_step == 0


def test_a_size_typed_a_key_at_a_time_is_solved_from_where_it_started(w):
    """Typing 100 into an angle passes through 1 and 10: each is solved from the sketch as it was when
    the dimension opened, so the shape of 10° doesn't leave 100° out of reach."""
    w.start_tutorial("sketch")
    sk = w.sketch
    pts = [sk.add_point(u, v) for u, v in [(0, 0), (50, 0), (60, 30), (25, 50), (-10, 30)]]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        sk.add_line(a, b)
    sk.constraints += [Constraint("horizontal", [0]), Constraint("phorizontal", [2, 4]), Constraint("equal", [1, 4])]
    w.sketcher.solve()
    w.view.sketch_sel = {("l", 0), ("l", 1)}
    w.add_constraint("angle")
    field = w.tool_bar.fields["value"]
    for text in ("1", "10", "100"):
        field.setText(text)
    w.tool_bar.finish()
    assert not w.tool_bar.active and sk.constraints[-1].kind == "angle" and sk.constraints[-1].value == 100
    assert sk.solve() and "repeat" not in sk.status


def test_sketching_and_constraints(w):
    w.start_tutorial("sketch")
    sk = w.sketch
    pts = [sk.add_point(u, v) for u, v in [(0, 0), (50, 0), (60, 30), (25, 50), (-10, 30)]]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        sk.add_line(a, b)
    w.sketcher.solve()
    advance(w)
    not_yet(w)
    w.view.sketch_sel = {("l", 0), ("l", 2)}
    w.add_constraint("equal")
    advance(w)
    w.view.sketch_sel = {("l", 0), ("l", 1)}
    w.add_constraint("angle")
    keep(w)
    advance(w)
    w.view.sketch_sel = {("l", 3)}
    w.add_constraint("distance")
    keep(w)
    advance(w)
    c = sk.add_circle(sk.add_point(25, 20), 5)
    w.view.sketch_sel = {("c", c)}
    w.add_constraint("diameter")
    keep(w, value=12)
    advance(w)
    line = sk.add_line(sk.add_point(25, -5), sk.add_point(25, 55))
    w.view.sketch_sel = {("l", line)}
    w.toggle_construction()
    advance(w)
    sk.constraints.append(Constraint("symmetry", [pts[0], pts[1], line]))
    w.sketcher.solve()
    advance(w)
    finish(w)


def test_revolve(w):
    w.start_tutorial("revolve")
    w.sketch.add_rect(10, 0, 30, 40)
    w.sketcher.solve()
    advance(w)
    w.finish_sketch()
    advance(w)
    w.revolve()
    not_yet(w)
    keep(w)
    advance(w)
    i = next(k for k, f in enumerate(w.doc.features) if f.kind == "revolve")
    w.features.setCurrentRow(i)
    w.edit_feature(w.features.currentItem())
    keep(w, angle=270)
    advance(w)
    cut = faces(w, lambda f: f.normal is not None and abs(f.normal[1]) < 0.1)[0]
    select(w, faces=[cut])
    w.shell()
    keep(w)
    advance(w)
    finish(w)


def test_holes_patterns_and_threads(w):
    w.start_tutorial("holes")
    select(w, faces=[top(w)])
    w._face_click = (top(w), (15.0, 25.0, 12.0))  # (clicked near its left end)
    w.hole()
    w.tool_bar.set_values({"size": "M6"})
    keep(w)
    advance(w)
    select(w, edges=[rim(w, (15, 25), z=12.0, r=3.3)])  # (a rim names the hole, as its wall does)
    w.pattern()
    assert w.tool_bar.choices["type"][1].current == "linear"  # (a rim alone isn't an axis to turn about)
    keep(w, count=3, spacing=20)
    advance(w)
    select(w, edges=[rim(w, (15, 25), z=12.0, r=3.3)])
    w.mirror_step()
    keep(w)
    advance(w)
    select(w, edges=[rim(w, (15, 25), z=12.0, r=3.3)])
    w.thread()
    keep(w)
    advance(w)
    finish(w)


def test_shaping_a_body(w):
    w.start_tutorial("shape")
    select(w, faces=[top(w)])
    w.pushpull()
    keep(w, value=5) if "value" in w.tool_bar.fields else keep(w)
    advance(w)
    m = w.doc.mesh
    upright = next(i for i, e in enumerate(m.edges) if abs(e.mid[0]) < 1e-6 and abs(e.mid[1]) < 1e-6)
    select(w, edges=[upright])
    w.fillet()
    keep(w, value=6)
    advance(w)
    m = w.doc.mesh
    zmax = max(e.mid[2] for e in m.edges)
    edge = next(i for i, e in enumerate(m.edges) if abs(e.mid[2] - zmax) < 1e-6 and abs(e.mid[1]) < 1e-6
                and 20 < e.mid[0] < 60)
    select(w, edges=[edge])
    w.chamfer()
    keep(w, value=2)
    advance(w)
    side = faces(w, lambda f: f.normal is not None and f.normal[0] > 0.9)[0]
    select(w, faces=[side])
    w.tilt_face()
    keep(w)
    advance(w)
    bottom = faces(w, lambda f: f.normal is not None and f.normal[2] < -0.9)[0]
    select(w, faces=[bottom])
    w.shell()
    keep(w)
    advance(w)
    finish(w)


def test_variables_and_variants(w):
    w.start_tutorial("variables")
    assert w.set_variables({"width": 60.0})
    advance(w)
    w.enter_sketch(0)
    not_yet(w)
    c = next(c for c in w.sketch.constraints if c.value == 60.0)
    c.expression = "width"
    w.sketcher.solve()
    advance(w)
    w.finish_sketch()
    advance(w)
    not_yet(w)
    assert w.set_variables({"width": 90.0})
    advance(w)
    w.variants_tool.add("Small")
    not_yet(w)
    w.variants_tool.add("Large")
    advance(w)
    finish(w)


def test_assembly(w):
    w.start_tutorial("assembly")
    hole = round_faces(w, near=(20, 20))[0]
    select(w, faces=[hole])
    w.construct_axis()
    keep(w)
    advance(w)
    pin = round_faces(w, near=(90, 20))[0]
    select(w, faces=[pin, hole])
    w.mate()
    keep(w)
    advance(w)
    body = w.doc.mesh.face_body[round_faces(w, near=(20, 20))[0]]
    pins = [k for k in range(len(w.doc.mesh.faces)) if w.doc.mesh.face_body[k] == w.doc.mesh.face_body[pin]]
    select(w, faces=pins)
    assert w._selected_bodies() is not None, body
    w.add_joint()
    keep(w)
    advance(w)
    assert w.drive_joint()
    keep(w)
    advance(w)
    w.explode()
    keep(w)
    advance(w)
    finish(w)


def test_sheet_metal(w, tmp_path):
    w.start_tutorial("sheet")
    assert w.sheet_metal()
    keep(w)
    advance(w)
    assert w.add_flange([(40, 50, 2)])
    keep(w)
    advance(w)
    assert w.add_flange([(40, 0, 2)])
    keep(w, **{"from": 15, "to": 15})
    advance(w)
    assert w.save_flat_pattern(str(tmp_path / "flat.dxf"))
    advance(w)
    finish(w)


def test_standard_parts(w):
    w.start_tutorial("parts")
    select(w, edges=[rim(w, (15, 15))])
    d = w.library_tool.open()
    w.library_tool._ok()
    assert not d.isVisible()
    not_yet(w)  # (placed, not yet kept)
    keep(w)
    advance(w)
    select(w, edges=[rim(w, (65, 35))])
    w.library_tool.open()
    assert w.library_tool.every.isEnabled() and w.library_tool.nut.isEnabled()
    w.library_tool.every.setChecked(True)
    w.library_tool.washer.setChecked(True)
    w.library_tool.nut.setChecked(True)
    assert len(w.library_tool.like()) == 2  # (four holes: this one, and two of the others; one has its screw)
    w.library_tool._ok()
    advance(w)
    assert not w.check_interference()  # (no second screw in the first hole)
    w.mass_properties()
    advance(w)
    w.check_interference()
    advance(w)
    finish(w)


def test_inspect_and_share(w, monkeypatch, tmp_path):
    w.start_tutorial("inspect")
    bottom = faces(w, lambda f: f.normal is not None and f.normal[2] < -0.9)[0]
    select(w, faces=[top(w)])
    not_yet(w)
    w.view.sel_faces.add(bottom)
    advance(w)
    select(w)
    w.section_view()
    keep(w)
    advance(w)
    w.analyse("thickness")
    w.tool_bar.cancel()
    advance(w)
    dlg = w.open_drawing()
    dlg.close()
    advance(w)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "part.step"), ""))
    w.file_export()
    assert os.path.exists(tmp_path / "part.step")
    advance(w)
    finish(w)


def test_script_steps(w):
    w.start_tutorial("script")
    ok, why = w.script_tool.apply(tutorial_script("bd.Box(10, 10, 10)"))
    assert ok, why
    advance(w)
    assert w.set_variables({"size": 20.0})
    not_yet(w)
    i = next(k for k, f in enumerate(w.doc.features) if f.kind == "script")
    ok, why = w.script_tool.apply(tutorial_script("bd.Box(size, size, size)"), index=i)
    assert ok, why
    advance(w)
    finish(w)


def tutorial_script(shape: str) -> str:
    return f"import build123d as bd\nresult = bd.Pos(100, 0, 0) * {shape}\n"
