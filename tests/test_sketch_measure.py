"""Measurements of a sketch selection in the selection tag."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad.sketch import Sketch, standard_plane
from rcad.sketch_measure import measure
from rcad.units import INCH


def sk():
    s = Sketch(standard_plane("XZ"))
    s.add_rect(0, 0, 40, 20)  # points 0..3, lines 0..3 (0 along the bottom)
    s.add_line(s.add_point(0, 0), s.add_point(30, 30))  # line 4, at 45°
    s.add_circle(s.add_point(60, 10), 5)  # point 5 is its centre
    c = s.add_point(60, 40)
    s.add_arc(c, s.add_point(70, 40), s.add_point(50, 40))  # the top half, R 10
    s.add_spline([s.add_point(*q) for q in [(0, 50), (10, 60), (20, 50)]])
    return s


def test_points():
    s = sk()
    assert measure(s, {("p", 2)}) == ["U 40 · V 20 mm", "X 40 · Y 0 · Z 20"]  # (XZ: v runs up Z)
    assert measure(s, {("p", 0), ("p", 2)}) == [f"Distance {round(math.hypot(40, 20), 3):g} mm", "ΔU 40 ΔV 20 mm"]
    assert measure(s, {("p", 2), ("l", 0)}) == ["Distance 20 mm (square to the line)"]
    assert measure(s, {("p", 0), ("c", 0)}) == [f"Distance {round(math.hypot(60, 10) - 5, 3):g} mm to the curve",
                                               f"{round(math.hypot(60, 10), 3):g} mm to its centre"]


def test_curves():
    s = sk()
    assert measure(s, {("l", 4)}) == [f"Length {round(30 * math.sqrt(2), 3):g} mm", "at 45° to U"]
    assert measure(s, {("c", 0)}) == ["Ø 10 mm", f"Round {round(10 * math.pi, 3):g} mm"]
    assert measure(s, {("a", 0)}) == ["R 10 mm", f"Length {round(10 * math.pi, 3):g} mm", "180°"]
    assert measure(s, {("l", 0), ("l", 4)}) == ["Angle 45°"]
    assert measure(s, {("l", 0), ("l", 2)}) == ["Gap 20 mm (parallel)"]
    assert measure(s, {("l", 0), ("l", 1), ("l", 2)}) == ["Length 100 mm"]
    assert measure(s, {("c", 0), ("a", 0)}) == ["Centres 30 mm apart"]
    assert measure(s, {("s", 0)})[0].startswith("Length 29.5")
    assert measure(s, {("l", 0)}, INCH) == ["Length 1.5748 in", "at 0° to U"]
    assert measure(s, {("p", 0), ("p", 1), ("p", 2)}) == []


def test_the_tag_shows_them(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.new_sketch()
    w.sketch.add_rect(0, 0, 40, 20)
    w.sketcher.solve()
    w.view.sketch_sel = {("l", 0)}
    w._update_regions()
    assert w.sel_tag.text() == "Line — Length 40 mm · at 0° to U"
