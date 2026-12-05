"""The sketch's Spline tool (B): click points and a smooth curve runs through them. Clicking the last
point again (a double-click), Enter or Esc finishes it; clicking the first point closes it into a
loop. Drawn off the end of a single line, it leaves along that line (a tangent the line keeps)."""
from __future__ import annotations

import math

import numpy as np
from build123d import Edge

from .sketch import Constraint


def curve_through(uvs, closed=False, n=96) -> list[tuple[float, float]]:
    """Points along the smooth curve through uvs (as the sketch would make it), for previews."""
    pts = [q for k, q in enumerate(uvs) if k == 0 or math.dist(q, uvs[k - 1]) > 1e-9]
    if closed and len(pts) > 1 and math.dist(pts[0], pts[-1]) < 1e-9:
        pts.pop()
    if len(pts) < (3 if closed else 2):
        return list(pts)
    try:
        e = Edge.make_spline([(u, v, 0.0) for u, v in pts], periodic=closed)
    except Exception:
        return list(pts)
    return [(q.X, q.Y) for q in (e @ t for t in np.linspace(0, 1, n))]


class SplineToolMixin:
    """Mixed into MainWindow."""

    _spline_pts: list | None = None  # the points clicked so far (sketch point indices)
    _spline_new: set | None = None  # those the tool made (not existing points it snapped to)

    def _spline_click(self, pi, uv, snap):
        sk = self.sketch
        if self._spline_pts is None:
            self._spline_pts, self._spline_new = [], set()
        pts = self._spline_pts
        if pi is not None and pts and pi == pts[-1]:
            self.finish_spline()  # the last point again: a double-click
            return
        if pi is not None and len(pts) >= 3 and pi == pts[0]:
            pts.append(pi)
            self.finish_spline()  # back to the first point: a loop
            return
        if pi is None:
            pi = sk.add_point(*uv)
            self._spline_new.add(pi)
            if snap is not None:
                self.sketcher.auto_constrain(snap.constraints(pi))
        pts.append(pi)
        sk.version += 1
        self.pending = (pi, tuple(sk.points[pi]))
        self.sketcher.solve()
        self.statusBar().showMessage(
            "Click the next point; double-click, Enter or Esc to finish, the first point to close it.", 6000)

    def finish_spline(self) -> bool:
        """End the spline being drawn: kept with two points or more, a lone new point removed."""
        if self._spline_pts is None or self.mode != "sketch":
            return False
        pts, made = self._spline_pts, self._spline_new or set()
        self._spline_pts, self._spline_new = None, None
        self.pending = None
        self.view.preview = []
        sk = self.sketch
        if len(set(pts)) < 2:
            for p in sorted(made, reverse=True):
                if not any(p in ab for ab in sk.lines) and not any(p in sp for sp in sk.splines):
                    sk.delete("p", p)
            sk.version += 1
            self.sketcher.solve()
            return False
        i = sk.add_spline(pts)
        start = pts[0]
        along = [j for j, ab in enumerate(sk.lines) if start in ab]
        if not sk.spline_closed(i) and len(along) == 1 and start not in made:
            sk.constraints.append(Constraint("tangent_spline", [along[0], i]))  # carry on along the line
        sk.version += 1
        self.sketcher.solve()
        self.statusBar().showMessage(f"Spline through {len(set(pts))} points"
                                     f"{', closed' if sk.spline_closed(i) else ''}.", 4000)
        return True

    def _spline_preview(self, uv):
        """The curve through the points so far and the pointer."""
        sk, pl = self.sketch, self.sketch.plane
        uvs = [tuple(sk.points[p]) for p in self._spline_pts or []] + [tuple(uv)]
        self.view.preview = [np.array([pl.to3d(*q) for q in curve_through(uvs)])]
