"""Triangle meshes (an STL's or a 3MF's) made into solids, and made simpler: corners as an (n, 3) array
of points, triangles as an (m, 3) array of corner numbers, counter-clockwise seen from outside."""
from __future__ import annotations

import numpy as np


def weld(pts, tris, digits: int = 6, first: int = 0):
    """The same mesh with corners at the same place (rounded to `digits` decimals) made one, and
    triangles that are then a line or a point left out. (Corners are counted from `first`.)"""
    pts, tris = np.asarray(pts, float).reshape(-1, 3), np.asarray(tris, np.int64).reshape(-1, 3) - first
    if not len(tris):
        return pts[:0], tris
    _, one, same = np.unique(np.round(pts, digits) + 0.0, axis=0, return_index=True, return_inverse=True)
    return compact(pts[one], same.reshape(-1)[tris])


def compact(pts, tris):
    """Without collapsed triangles and corners nothing uses."""
    used, tris = np.unique(tris[_whole(tris)], return_inverse=True)
    return pts[used], tris.reshape(-1, 3)


def _edges(tris):
    """(each edge once as (low, high) corners, how many triangles use it)"""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def problem(tris) -> str | None:
    """Why a mesh can't be made solid, or None."""
    if not len(tris):
        return "has no triangles"
    _, uses = _edges(tris)
    n = int((uses == 1).sum())
    if n:
        return f"isn't closed: the mesh has holes ({n} open edges); repair it in a mesh tool first"
    if (uses > 2).any():
        return "has edges shared by more than two triangles: repair the mesh first"
    return None


def volume(pts, tris) -> float:
    if not len(tris):
        return 0.0
    p = pts - pts[tris[0, 0]]
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def pieces(pts, tris) -> list[list]:
    """The separate bodies of a closed mesh, each [outside triangles, a cavity's triangles, ...],
    all facing the right way (a file whose triangles face inward is turned right side out)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if volume(pts, tris) < 0:
        tris = tris[:, ::-1]
    i, j = tris[:, [0, 1]].ravel(), tris[:, [1, 2]].ravel()
    n, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pts),) * 2), directed=False)
    if n == 1:
        return [[tris]]
    order = np.argsort(label[tris[:, 0]], kind="stable")
    cuts = np.flatnonzero(np.diff(label[tris[order, 0]])) + 1
    bodies, cavities = [], []
    for part in np.split(tris[order], cuts):
        v, p = volume(pts, part), pts[part.ravel()]
        (bodies if v > 0 else cavities).append((abs(v), p.min(0), p.max(0), part))
    out = [[b[3]] for b in bodies]
    for v, lo, hi, part in cavities:
        around = [k for k, b in enumerate(bodies) if b[0] > v and (b[1] <= lo).all() and (b[2] >= hi).all()]
        if around:  # a hollow in the smallest body it lies within
            out[min(around, key=lambda k: bodies[k][0])].append(part)
        else:  # a body of its own, inside out
            out.append([part[:, ::-1]])
    return out


def flattened(pts, tris):
    """The points with a file's rounding taken out: a flat area's corners, written to six figures or so,
    are put back onto one plane (or it couldn't be made one face). None moves further than that rounding."""
    eps = _rounding(pts)
    area = np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1)
    normal = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    normal /= np.maximum(area, 1e-30)[:, None]
    # the triangle across each side: sides sorted by their two ends come in pairs
    side = np.sort(np.stack([tris, tris[:, [1, 2, 0]]], axis=2).reshape(-1, 2), axis=1)
    order = np.lexsort((side[:, 1], side[:, 0]))
    across = np.empty(len(side), np.int64)
    across[order[::2]], across[order[1::2]] = order[1::2] // 3, order[::2] // 3
    across = across.reshape(-1, 3)
    # two triangles are near enough flat when the far corners of each are on the other's plane
    off = np.zeros((len(tris), 3))
    for k in range(3):
        far = pts[tris[across[:, k]]] - pts[tris[:, 0]][:, None]
        off[:, k] = np.abs(np.einsum("ijk,ik->ij", far, normal)).max(axis=1)
    facing = np.einsum("ijk,ik->ij", normal[across], normal) > 0.9
    slim = area < 1e-3 * np.sqrt(((pts[tris] - pts[tris[:, [1, 2, 0]]]) ** 2).sum(axis=2).max(axis=1)) ** 2
    maybe = (((off < 10 * eps) & facing) | slim[:, None] | slim[across]).any(axis=1)
    done = np.zeros(len(tris), bool)
    near = across.tolist()
    planes, of = [], []  # (normal, distance, size) of each flat area, and its corners
    for seed in np.argsort(-area, kind="stable").tolist():
        if done[seed] or not maybe[seed] or slim[seed]:
            continue
        n, c = normal[seed], pts[tris[seed]].mean(axis=0)
        area_of, corners = {seed}, tris[seed]
        for _ in range(6):  # grow over what is on the plane, fit the plane to that, and again
            fits = _Fits(pts, tris, normal, slim, n, c, eps, done)
            grown, todo = set(area_of), list(area_of)
            while todo:
                for j in near[todo.pop()]:
                    if j not in grown and fits(j):
                        grown.add(j)
                        todo.append(j)
            if len(grown) == len(area_of):
                break
            area_of, corners = grown, np.unique(tris[list(grown)])
            c, n = _plane(pts[corners], n)
        if len(area_of) > 1:
            done[list(area_of)] = True
            planes.append((n, float(n @ c), float(area[list(area_of)].sum())))
            of.append(corners)
    if not planes:
        return pts
    n = np.array([p[0] for p in planes])
    d = np.array([p[1] for p in planes])
    which = np.repeat(np.arange(len(of)), [len(c) for c in of])
    corner = np.concatenate(of)
    # each corner's planes, the one of the largest area first
    order = np.lexsort((-np.array([p[2] for p in planes])[which], corner))
    which, corner = which[order], corner[order]
    place = np.arange(len(corner)) - np.searchsorted(corner, corner)
    out = pts.copy()
    left = np.ones(len(pts), bool)
    for most in (len(planes), 3, 2, 1):  # on all its planes; or, where it can't be or that's too far, the largest
        use = left[corner] & (place < most)
        moved = _onto(pts, n[which[use]], d[which[use]], corner[use])
        miss = np.zeros(len(pts))
        np.maximum.at(miss, corner[use], np.abs(np.einsum("ij,ij->i", n[which[use]], moved[corner[use]]) - d[which[use]]))
        fine = left & (np.linalg.norm(moved - pts, axis=1) < 4 * eps) & (miss < 1e-4 * eps)
        out[fine] = moved[fine]
        left &= ~fine
    return out


def _onto(pts, n, d, corner):
    """Each corner moved by the least that puts it on all of its planes (normals n, distances d)."""
    a = np.zeros((len(pts), 3, 3))
    np.add.at(a, corner, n[:, :, None] * n[:, None, :])
    back = np.linalg.pinv(a, rcond=1e-5, hermitian=True)
    out = pts.copy()
    for _ in range(4):
        b = np.zeros((len(pts), 3))
        np.add.at(b, corner, n * (d - np.einsum("ij,ij->i", n, out[corner]))[:, None])
        out += np.einsum("ijk,ik->ij", back, b)
    return out


class _Fits:
    """Whether a triangle lies on a plane and faces its way."""

    def __init__(self, pts, tris, normal, slim, n, c, eps, done):
        self.pts, self.tris, self.normal, self.slim = pts, tris, normal, slim
        self.n, self.c, self.eps, self.done = n, c, eps, done

    def __call__(self, j) -> bool:
        if self.done[j] or not (self.slim[j] or self.normal[j] @ self.n > 0.999):
            return False
        return bool(np.abs((self.pts[self.tris[j]] - self.c) @ self.n).max() < 3 * self.eps)


def _plane(p, like):
    """The middle of some points and the normal of the plane nearest them, facing the way of `like`."""
    c = p.mean(axis=0)
    n = np.linalg.eigh((p - c).T @ (p - c))[1][:, 0]
    return c, n if n @ like > 0 else -n


def _rounding(pts) -> float:
    """How far off a file's numbers may put a corner."""
    return max(1e-6 * float(np.abs(pts).max()), 3e-6)


def _heights(pts, tris):
    """(how far each triangle's nearest corner is from its longest side, which side that is: k from corner k
    to the next, its length, its shortest side's length)"""
    p = pts[tris]
    side = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)
    long = side.argmax(axis=1)
    most = side.max(axis=1)
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return area / np.maximum(most, 1e-30), long, most, side.min(axis=1)


def without_slivers(pts, tris):
    """The same closed mesh without triangles that are only a line (three corners in a row, as programs leave
    where a side has a corner of another part of the mesh along it): no face can be made of one. The triangle
    across a sliver's long side takes in its middle corner; a side of no length is made one corner. Nothing
    moves further than the file's rounding. As it was if that can't be done cleanly."""
    eps = _rounding(pts)
    if not (_heights(pts, tris)[0] < eps).any():
        return pts, tris
    live = {k: tuple(t) for k, t in enumerate(tris.tolist())}
    by_side: dict = {}  # (from, to) → the triangle with that side
    at: dict = {}  # corner → its triangles
    for k, t in live.items():
        for j in range(3):
            by_side[t[j], t[(j + 1) % 3]] = k
            at.setdefault(t[j], set()).add(k)
    if len(by_side) != 3 * len(live):
        return pts, tris
    fresh = len(live)

    def drop(k):
        t = live.pop(k)
        for j in range(3):
            by_side.pop((t[j], t[(j + 1) % 3]), None)
            at[t[j]].discard(k)
        slim.pop(k, None)

    def add(t):
        nonlocal fresh
        k, fresh = fresh, fresh + 1
        live[k] = t
        for j in range(3):
            by_side[t[j], t[(j + 1) % 3]] = k
            at[t[j]].add(k)
        h, long, _, short = _heights(pts, np.array([t]))
        if h[0] < eps:
            slim[k] = (int(long[0]), float(short[0]))

    def around(v):
        return {c for k in at[v] for c in live[k]} - {v}

    slim: dict = {}  # sliver → (its longest side, its shortest side's length)
    h, long, _, short = _heights(pts, tris)
    for k in np.flatnonzero(h < eps).tolist():
        slim[k] = (int(long[k]), float(short[k]))
    for _ in range(20 * len(slim) + 100):
        if not slim:
            break
        done = False
        for beside_sliver in (False, True):  # (a run of slivers is taken in from its end)
            for k, (j, short_side) in list(slim.items()):
                t = live[k]
                if short_side < eps:  # two corners in one place: one corner
                    a, b = min(((t[i], t[(i + 1) % 3]) for i in range(3)),
                               key=lambda s: float(np.linalg.norm(pts[s[0]] - pts[s[1]])))
                    if len(around(a) & around(b)) != 2:
                        continue  # (it would pinch the mesh)
                    moved = [live[q] for q in at[b]]
                    for q in list(at[b]):
                        drop(q)
                    for q in moved:
                        if a not in q:
                            add(tuple(a if c == b else c for c in q))
                    done = True
                    break
                a, c, b = t[j], t[(j + 1) % 3], t[(j + 2) % 3]  # b lies on the side from a to c
                other = by_side.get((c, a))
                if other is None or (other in slim) != beside_sliver:
                    continue
                d = next(v for v in live[other] if v not in (a, c))
                if d == b:  # the two lie on each other: nothing between them
                    drop(k)
                    drop(other)
                elif b in around(d):
                    continue
                else:
                    drop(k)
                    drop(other)
                    add((c, b, d))
                    add((b, a, d))
                done = True
                break
            if done:
                break
        if not done:
            break
    if slim or not live:
        return pts, tris
    p, t = compact(pts, np.array(list(live.values()), np.int64))
    return (p, t) if problem(t) is None else (pts, tris)


def solids(pts, tris) -> list:
    """The mesh's bodies as solids, flat areas merged into single faces. (It must be closed: see problem.)"""
    pts, tris = without_slivers(np.asarray(pts, float), np.asarray(tris, np.int64))
    flat = _solids(flattened(pts, tris), tris)
    return flat if all(s.is_valid for s in flat) else _solids(pts, tris)


def _solids(pts, tris) -> list:
    from build123d import Shape, Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    vert = [BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex() for p in np.asarray(pts, float).tolist()]
    edges = {(a, b): BRepBuilderAPI_MakeEdge(vert[a], vert[b]).Edge() for a, b in _edges(tris)[0].tolist()}
    out = []
    for shells in pieces(pts, tris):
        make = BRepBuilderAPI_MakeSolid(_shell(shells[0], edges))
        for cavity in shells[1:]:
            make.Add(_shell(cavity, edges))
        for linear, angular in ((1e-6, 1e-9), (1e-7, 1e-12)):  # (looser merges more, now and then badly)
            unify = ShapeUpgrade_UnifySameDomain(make.Solid(), True, True, True)
            unify.SetLinearTolerance(linear)
            unify.SetAngularTolerance(angular)
            unify.Build()
            got = [Solid(q.wrapped) for q in Shape.cast(unify.Shape()).solids()]
            if all(s.is_valid for s in got):
                break
        out += [s for s in got if s.volume > 1e-12]
    return out


def _shell(tris, edges):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.TopoDS import TopoDS, TopoDS_Shell
    builder, shell = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(shell)
    for a, b, c in tris.tolist():
        w = BRepBuilderAPI_MakeWire()
        for e in ((a, b), (b, c), (c, a)):
            w.Add(edges[e] if e[0] < e[1] else TopoDS.Edge(edges[e[::-1]].Reversed()))
        f = BRepBuilderAPI_MakeFace(w.Wire(), True)
        if f.IsDone():
            builder.Add(shell, f.Face())
    shell.Closed(True)
    return shell


def from_solid(solid):
    """(points, triangles) of a solid whose faces are all flat, its corners exactly where they are.
    Raises ValueError for one with curved faces."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    faces = solid.faces()
    if any(f.geom_type.name != "PLANE" for f in faces) or any(e.geom_type.name != "LINE" for e in solid.edges()):
        raise ValueError("only a body made from a mesh can be simplified")
    BRepMesh_IncrementalMesh(solid.wrapped, 1e6, False, 3.0, False)
    pts, tris, base = [], [], 0
    for f in faces:
        loc = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f.wrapped, loc)
        if t is None:
            raise ValueError("a face couldn't be split into triangles")
        move = loc.Transformation()
        pts += [t.Node(k).Transformed(move).Coord() for k in range(1, t.NbNodes() + 1)]
        turn = -1 if f.wrapped.Orientation() == TopAbs_REVERSED else 1
        tris += [[base + k - 1 for k in t.Triangle(i).Get()][::turn] for i in range(1, t.NbTriangles() + 1)]
        base += t.NbNodes()
    for digits in (6, 5, 4, 3):  # (a corner is written a hair apart on faces that aren't quite flat)
        p, t = weld(pts, tris, digits)
        why = problem(t)
        if why is None:
            return p, t
    raise ValueError(f"the mesh {why}")


def simplify(pts, tris, tol: float, target: int = 0):
    """A closed mesh with fewer triangles, none of the old corners further than `tol` off it: corners are
    merged into a neighbour, those that change the shape least first, until no more may go (or there are no
    more than `target` triangles). Corners left are where they were, so flat faces stay flat.
    (Garland and Heckbert's quadric errors choose what goes, many merges at a time: each goes ahead when it
    is the cheapest of all that touch the same triangles. How far off it leaves things is then measured.)
    Returns (points, triangles, the furthest off any old corner has been)."""
    pts, tris = compact(np.asarray(pts, float), np.asarray(tris, np.int64))
    if tol <= 0 or not len(tris):
        return pts, tris, 0.0
    middle = (pts.min(0) + pts.max(0)) / 2
    pts = pts - middle
    m = _Merging(pts, tris, tol)
    for share in (1e-3, 0.03, 0.1, 0.3, 1.0):  # the least change first
        m.refused = np.zeros(0, np.int64)
        while len(m.tris) > max(target, 4) and m.step(tol * share):
            m.shrink()
    pts, tris = compact(m.pts, m.tris)
    return pts + middle, tris, m.worst


class _Merging:
    """A mesh while its corners are merged."""

    def __init__(self, pts, tris, tol):
        self.pts, self.tris, self.tol = pts, tris, tol
        self.quad = _quadrics(pts, tris)
        self.gone = np.zeros((0, 3))  # the corners merged away
        self.on = np.zeros(0, np.int64)  # and the triangle each is nearest now
        self.refused = np.zeros(0, np.int64)  # merges that did no good, as from * (number of corners) + to
        self.worst = 0.0
        self.rng = np.random.default_rng(0)

    def shrink(self):
        """Leave the merged corners behind, once there are many."""
        n = len(self.pts)
        used = np.unique(self.tris)
        if len(used) > 0.6 * n:
            return
        new = np.full(n, -1)
        new[used] = np.arange(len(used))
        u, v = new[self.refused // n], new[self.refused % n]
        self.refused = (u * len(used) + v)[(u >= 0) & (v >= 0)]
        self.pts, self.quad, self.tris = self.pts[used], self.quad[used], new[self.tris]

    def step(self, limit: float) -> bool:
        """One round of merges none of which share a triangle; False when hardly any are left to try."""
        u, v = self._cheapest(limit)
        n = len(self.pts)
        if len(u) <= n // 1000:  # (the last few aren't worth a round each)
            return False
        ok = self._sound(u, v)
        self.refused = np.concatenate([self.refused, (u * n + v)[~ok]])
        u, v = u[ok], v[ok]
        if len(u):
            ok, old, best = self._close(u, v)
            self.refused = np.concatenate([self.refused, (u * n + v)[~ok]])
            to = np.arange(n)
            to[u[ok]] = v[ok]
            np.add.at(self.quad, v[ok], self.quad[u[ok]])
            hit = to != np.arange(n)
            ring = hit[self.tris].any(axis=1)
            changed = np.zeros(n, bool)
            changed[self.tris[ring]] = True
            moved = ring[self.on[old]]
            self.on[old[moved]] = best[:len(old)][moved]
            self.gone = np.concatenate([self.gone, self.pts[u[ok]]])
            self.on = np.concatenate([self.on, best[len(old):][ok]])
            tris = to[self.tris]
            keep = _whole(tris)
            self.tris, self.on = tris[keep], (np.cumsum(keep) - 1)[self.on]
            # what is round a merge has changed: try it again
            self.refused = self.refused[~(changed[self.refused // n] | changed[self.refused % n])]
        return True

    def _cheapest(self, limit: float):
        """Merges (from, to) that leave each end's planes no more than `limit` off on the whole, each the
        cheapest of all that touch its triangles."""
        n, tris = len(self.pts), self.tris
        u, v = tris.ravel(), tris[:, [1, 2, 0]].ravel()  # (closed: each edge comes up once each way)
        keep = ~np.isin(u * n + v, self.refused)
        u, v = u[keep], v[keep]
        at = np.concatenate([self.pts[v], np.ones((len(v), 1))], axis=1)
        cost = np.zeros(len(u))
        for end in (u, v):
            q = self.quad[end]
            off = np.einsum("ij,ijk,ik->i", at, q[:, :16].reshape(-1, 4, 4), at)
            cost = np.maximum(cost, off / np.maximum(q[:, 16], 1e-30))
        keep = cost <= limit * limit
        u, v, cost = u[keep], v[keep], cost[keep]
        # near enough the same cost in no order (or few would be the cheapest around)
        order = np.lexsort((self.rng.random(len(u)), np.round(np.log2(np.maximum(cost, limit * limit * 1e-6)))))
        u, v = u[order], v[order]
        rank = np.arange(len(u))
        best = np.full(n, len(u))
        np.minimum.at(best, u, rank)
        np.minimum.at(best, v, rank)
        of_tri = best[tris].min(axis=1)
        around = np.full(n, len(u))
        for c in range(3):
            np.minimum.at(around, tris[:, c], of_tri)
        go = (around[u] == rank) & (around[v] == rank)
        return u[go], v[go]

    def _sound(self, u, v):
        """Which merges keep the surface whole: none pinched, turned over or squeezed to a line."""
        from scipy.sparse import coo_matrix
        n, tris, pts = len(self.pts), self.tris, self.pts
        # the two ends must share just the two corners across their edge, and not be a tetrahedron's
        link = coo_matrix((np.ones(tris.size), (tris.ravel(), tris[:, [1, 2, 0]].ravel())), shape=(n, n)).tocsr()
        link.data[:] = 1
        a, b = link[u], link[v]
        shared = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        ok = (shared == 2) & ~((np.diff(a.indptr) == 3) & (np.diff(b.indptr) == 3))
        to = np.arange(n)
        to[u] = v
        new = to[tris]
        moved = np.flatnonzero((new != tris).any(axis=1) & (new[:, 0] != new[:, 1]) & (new[:, 1] != new[:, 2])
                               & (new[:, 2] != new[:, 0]))
        old, now = pts[tris[moved]], pts[new[moved]]
        n0 = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        n1 = np.cross(now[:, 1] - now[:, 0], now[:, 2] - now[:, 0])
        s0, s1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
        longest = np.sqrt(((now - now[:, [1, 2, 0]]) ** 2).sum(axis=2).max(axis=1))
        folds = s1 <= np.maximum(1e-3 * longest ** 2, 1e-5 * longest)
        folds &= s1 < s0  # (one that was a sliver already may stay one, if it gets no worse)
        folds |= (np.einsum("ij,ij->i", n0, n1) < 0.5 * s0 * s1) & (s0 > 1e-10)
        wrong = np.zeros(n, bool)
        was = tris[moved][folds]
        wrong[was[to[was] != was]] = True
        return ok & ~wrong[u]

    def _close(self, u, v):
        """Which merges leave every corner merged away so far within `tol` of the surface, and where those
        on the triangles they change would then be: (ok, corners, the triangle each is on). The triangles
        round a merged corner are replaced by fewer over the same patch, so only those are looked at."""
        n, m = len(self.pts), len(u)
        to, merge = np.arange(n), np.full(n, -1)
        to[u], merge[u] = v, np.arange(m)
        of_tri = merge[self.tris].max(axis=1)  # (a triangle has one merged corner at most)
        ring = np.flatnonzero(of_tri >= 0)
        new = to[self.tris[ring]]
        whole = _whole(new)
        ring, new = ring[whole], new[whole]
        order = np.argsort(of_tri[ring], kind="stable")
        ring, new = ring[order], new[order]
        start = np.searchsorted(of_tri[ring], np.arange(m + 1))
        old = np.flatnonzero(of_tri[self.on] >= 0)
        p = np.concatenate([self.gone[old], self.pts[u]])
        k = np.concatenate([of_tri[self.on[old]], np.arange(m)])
        many = start[k + 1] - start[k]
        first = np.cumsum(many) - many
        who = np.repeat(np.arange(len(p)), many)
        at = np.arange(len(who)) - np.repeat(first, many) + np.repeat(start[k], many)
        off = _off(p[who], self.pts[new[at]])
        least = np.minimum.reduceat(off, first)
        best = np.full(len(p), -1)
        hit = np.flatnonzero(off <= least[who])
        best[who[hit]] = ring[at[hit]]
        ok = np.ones(m, bool)
        ok[k[least > self.tol]] = False
        self.worst = max(self.worst, float(least[ok[k]].max(initial=0.0)))
        return ok, old, best


def _whole(tris):
    a, b, c = tris.T
    return (a != b) & (b != c) & (c != a)


def _off(p, tri):
    """The distance of each point from its triangle."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    out = np.full(len(p), np.inf)
    inside = size > 1e-14
    for q, r in ((a, b), (b, c), (c, a)):
        way = r - q
        t = np.clip(np.einsum("ij,ij->i", p - q, way) / np.maximum(np.einsum("ij,ij->i", way, way), 1e-30), 0, 1)
        out = np.minimum(out, np.linalg.norm(p - q - t[:, None] * way, axis=1))
        inside &= np.einsum("ij,ij->i", np.cross(way, p - q), n) >= 0
    height = np.abs(np.einsum("ij,ij->i", p - a, n)) / np.maximum(size, 1e-30)
    return np.where(inside, height, out)


def _quadrics(pts, tris):
    """Per corner, the 4x4 matrix giving the sum of squared distances to its triangles' planes, each
    counted by its area, and the area."""
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    size = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, size, out=np.zeros_like(n), where=size > 1e-14)
    plane = np.concatenate([n, -np.einsum("ij,ij->i", n, pts[tris[:, 0]])[:, None]], axis=1)
    k = np.concatenate([(plane[:, :, None] * plane[:, None, :]).reshape(-1, 16), np.ones((len(n), 1))], axis=1) * size
    return np.stack([np.bincount(tris.ravel(), np.repeat(k[:, c], 3), len(pts)) for c in range(17)], axis=1)
