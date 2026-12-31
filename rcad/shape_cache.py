"""What is worked out about a part's faces and edges, kept from one rebuild to the next. A step changes a few
faces; the others are the very same shapes afterwards (OpenCascade shares them), so their triangles, middles
and lengths needn't be worked out again: on an imported mesh of thousands of faces that is most of the time a
change takes."""
from __future__ import annotations

import numpy as np

MOST = 60000  # entries before the older ones go, however few rebuilds there were


class Kept:
    """Values by shape: the same one, in the same place, facing the same way. What two `turn`s haven't asked
    for is dropped."""

    def __init__(self):
        self.now: dict[int, list] = {}
        self.before: dict[int, list] = {}
        self.count = 0

    def get(self, shape, make, extra=None):
        """`make()` for this shape (and this `extra`: a tolerance, say), or what it gave last time."""
        key, w = hash(shape), shape.wrapped
        for kept in (self.now, self.before):
            for entry in kept.get(key, ()):
                if entry[1] == extra and entry[0].wrapped.IsEqual(w):
                    if kept is self.before:
                        self._put(key, entry)
                    return entry[2]
        value = make()
        self._put(key, (shape, extra, value))
        return value

    def _put(self, key, entry):
        if self.count >= MOST:
            self.turn()
        self.now.setdefault(key, []).append(entry)
        self.count += 1

    def turn(self):
        self.before, self.now, self.count = self.now, {}, 0


_faces, _edges, _bounds = Kept(), Kept(), Kept()


def turn():
    """A new part is being shown: forget what the last two didn't have."""
    for kept in (_faces, _edges, _bounds):
        kept.turn()


def _at(edge, t: float) -> np.ndarray:
    p = edge @ t
    return np.array([p.X, p.Y, p.Z], float)


def face_value(face, tol: float, make):
    return _faces.get(face, make, tol)


def edges_of(face) -> list:
    """The edges round a face. (Not to be changed: the list is kept.)"""
    return _bounds.get(face, face.edges)


def edge_facts(edge) -> tuple:
    """(type name, middle, points along it: 2 for a line, else 32; its length)"""
    def make():
        name = edge.geom_type.name
        n = 2 if name == "LINE" else 32
        return name, _at(edge, 0.5), np.array([_at(edge, i / (n - 1)) for i in range(n)]), float(edge.length)
    return _edges.get(edge, make)
