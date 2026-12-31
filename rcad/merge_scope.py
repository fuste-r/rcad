"""Which bodies an extrude joins or cuts: all it meets, or only the ones picked by clicking them in the view
while its settings are open (they show selected). The clicks land on the model as the step leaves it, so
they are traced back to the bodies before it."""
from __future__ import annotations

import numpy as np

from . import refs
from .kernel import _distance, _touch, _volume

NEAR = 0.1  # mm: a click on a round face's facets is a little off the body itself
SAMPLES = 8  # points along a body's edges that tell whether it lies in another


class MergeScope:
    def __init__(self, win, f, before):
        self.win, self.f = win, f
        self.solids = list(before.solids()) if before is not None else []
        self.offered = len(self.solids) > 1 or bool(f.ref_sigs)
        self.on = bool(f.ref_sigs)
        self.picked: set[int] | None = None  # (None: not chosen yet)
        if f.ref_sigs and before is not None:
            scale = max(float(before.bounding_box().diagonal), 1e-6)
            self.picked = set()
            for sig in f.ref_sigs:
                try:
                    self.picked.add(refs.resolve_body(self.solids, sig, scale))
                except refs.RefError:  # (it is gone: the others are kept)
                    continue

    def use(self, on: bool, distance: float, mode: str) -> str | None:
        """Take the settings as they are now: what is missing, or None. Picking starts with the bodies the
        step meets."""
        self.on = on
        if on and self.picked is None:
            self.picked = self._met(distance, mode)
        if on and not self.picked:
            self.show()
            return "Click the bodies to use"
        return None

    def _met(self, distance: float, mode: str) -> set[int]:
        f = self.f
        try:
            tool = self.win.doc.features[f.sketch_ref].sketch.solid(-distance if f.flip else distance, f.profiles, f.taper)
        except ValueError:
            return set()
        if tool is None:
            return set()
        near = {k for k, s in enumerate(self.solids) if _touch(s, tool)}
        if mode == "add":
            return near
        inside = {k for k in near if _volume(self.solids[k].intersect(tool)) > 1e-6}
        return inside or (set() if mode == "cut" else near)

    def signatures(self) -> list[dict]:
        return [refs.body_signature(self.solids[k]) for k in sorted(self.picked)] if self.on and self.picked else []

    def click(self, x, y) -> bool:
        """A click in the view while the settings are open: take the body under it, or leave it out. False
        when bodies aren't being picked."""
        if not self.on:
            return False
        v = self.win.view
        face, t = v.pick_face_hit(x, y)
        if face is None:
            return True
        o, d = v.camera.ray(x, y, v.width(), v.height())
        p = np.asarray(o) + t * np.asarray(d)
        off = [_distance(p, s)[0] for s in self.solids]
        k = int(np.argmin(off))
        if off[k] > NEAR:
            self.win.statusBar().showMessage("That is the new shape: click a body it can join or cut.", 5000)
            return True
        self.picked = (self.picked or set()) ^ {k}
        self.win._session_changed(self.win.tool_bar.values())
        return True

    def show(self) -> None:
        """Select the picked bodies in the view, as they are after the step."""
        v, mesh, part = self.win.view, self.win.doc.mesh, self.win.doc.part
        v.sel_faces.clear()
        if self.on and self.picked and mesh is not None and part is not None:
            now = list(part.solids())
            bodies = set().union(*(_became(self.solids[k], now) for k in self.picked))
            v.sel_faces.update(i for i, b in enumerate(mesh.face_body) if b in bodies)
        self.win._update_regions()
        self.win.tool_bar.set_hint("Click a body in the view to add it or leave it out" if self.on else "")

    def end(self) -> None:
        if self.offered:
            self.win.view.sel_faces.clear()
            self.win._update_regions()


def _points(solid) -> list:
    edges = solid.edges()
    return [tuple(edges[int(i)] @ 0.5) for i in np.linspace(0, len(edges) - 1, min(SAMPLES, len(edges)))]


def _became(body, now: list) -> set[int]:
    """Which of the bodies `now` are what is left of `body`, or what it was joined into."""
    def within(points, solid) -> bool:
        return bool(points) and all(_distance(p, solid)[0] < 1e-4 for p in points)
    left = {k for k, s in enumerate(now) if within(_points(s), body)}
    if left:
        return left
    mine = _points(body)
    return {k for k, s in enumerate(now) if within(mine, s)}
