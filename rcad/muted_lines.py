"""Lines of the model that aren't drawn: the ones picked to be muted (kept with the project, found again as
the model changes), and, when asked for, every line where the surface hardly bends (an imported mesh has one
between all its triangles). Muted lines still light up under the pointer and can be picked."""
from __future__ import annotations

import numpy as np

from . import refs

FLAT = 12.0  # degrees: where two faces meet at less than this, the line between them says little
NEAR = 1e-3  # mm: the same place
MANY = 20  # lines muted at once: more than these get the quick signature
MOST_LOOKED_FOR = 200  # lines that moved are looked for one by one, which takes a while for thousands


# -- lines between faces that are (nearly) flat to each other
def flat_edges(mesh) -> set[int]:
    """The edges where the surface bends by less than FLAT, and the seams of round faces. Kept with the mesh."""
    if mesh is None or not len(mesh.edges):
        return set()
    if getattr(mesh, "_flat", None) is None:
        mesh._flat = _flat_edges(mesh)
    return mesh._flat


def _flat_edges(mesh) -> set[int]:
    out = {i for i, seam in enumerate(mesh.edge_seam) if seam}
    straight = np.array([i for i, e in enumerate(mesh.edges) if len(e.polyline) == 2 and i not in out], int)
    left = [i for i, e in enumerate(mesh.edges) if len(e.polyline) != 2 and i not in out]
    if len(straight) and len(mesh.tris):  # by the two triangles along it
        tri = mesh.verts[mesh.tris].astype(float)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        ends = np.array([mesh.edges[i].polyline for i in straight], float)
        spots = np.round(np.concatenate([tri.reshape(-1, 3), ends.reshape(-1, 3)]) / NEAR).astype(np.int64)
        _, ids = np.unique(spots, axis=0, return_inverse=True)
        ids = ids.reshape(-1).astype(np.int64)
        corner, mine = ids[:len(tri) * 3].reshape(-1, 3), np.sort(ids[len(tri) * 3:].reshape(-1, 2), axis=1)
        sides = np.sort(corner[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        many = int(ids.max()) + 1
        keys, owner = sides[:, 0] * many + sides[:, 1], np.repeat(np.arange(len(tri)), 3)
        order = np.argsort(keys, kind="stable")
        keys, owner = keys[order], owner[order]
        want = mine[:, 0] * many + mine[:, 1]
        a, b = np.searchsorted(keys, want, "left"), np.searchsorted(keys, want, "right")
        two = b - a == 2
        bend = np.einsum("ij,ij->i", n[owner[a[two]]], n[owner[a[two] + 1]])
        out |= set(straight[two][bend > np.cos(np.radians(FLAT))].tolist())
        left += straight[~two].tolist()
    if left and mesh.shape is not None:  # a curved edge (or one the triangles don't tell): by its faces
        topo = refs.topology(mesh.shape)
        for i in left:
            edge = mesh._edge_shapes[i]
            faces = topo.faces_of(edge)
            if len(faces) != 2:
                continue
            p = edge @ 0.5
            n0, n1 = (np.asarray(refs._normal_at(f, p), float) for f in faces)
            if float(n0 @ n1) > np.cos(np.radians(FLAT)):
                out.add(i)
    return out


# -- lines picked to be muted
def find(part, sigs: list[dict]) -> list[set[int]]:
    """For each signature, the edges of `part` it means now: the edge itself, or the pieces a step cut it
    into. None: it is gone for now (a step switched off may bring it back)."""
    if part is None or not sigs:
        return [set() for _ in sigs]
    topo = refs.topology(part)
    types, mids, dirs, lengths = topo.edge_table()
    out, looked = [], 0
    for sig in sigs:
        off = mids - np.asarray(sig["mid"], float)
        if sig.get("dir") is not None:  # straight: whatever lies along it
            d = np.asarray(sig["dir"], float)
            along = off @ d
            aside = np.linalg.norm(off - along[:, None] * d, axis=1)
            fits = ((types == "LINE") & (np.abs(dirs @ d) > 0.9999) & (aside < NEAR)
                    & (np.abs(along) + lengths / 2 <= sig["length"] / 2 + NEAR))
        else:
            fits = (types == sig.get("type")) & (np.linalg.norm(off, axis=1) < NEAR)
        found = set(np.flatnonzero(fits).tolist())
        if not found and looked < MOST_LOOKED_FOR:
            looked += 1
            try:
                edge = refs.resolve_edge(topo, sig)
                k = next(k for k, e in enumerate(topo.edges) if e.wrapped.IsSame(edge.wrapped))
                new = refs.edge_signature(topo, edge, quick="twins" not in sig)
                sig.clear()
                sig.update(new)  # follow it
                found = {k}
            except (refs.RefError, StopIteration):
                pass
        out.append(found)
    return out


def change(part, sigs: list[dict], edges: set[int], mute: bool) -> list[dict]:
    """The signatures after muting `edges` (or showing them again)."""
    where = find(part, sigs)
    now = set().union(*where)
    want = now | edges if mute else now - edges
    kept = [(sig, at) for sig, at in zip(sigs, where) if at <= want]  # (and those that are gone for now)
    topo = refs.topology(part)
    rest = want - set().union(*(at for _sig, at in kept))
    return [sig for sig, _at in kept] + [refs.edge_signature(topo, topo.edges[k], quick=len(rest) > MANY)
                                        for k in sorted(rest)]
