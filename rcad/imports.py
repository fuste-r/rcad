"""Importing parts made elsewhere: STEP, IGES and BREP solids, and STL meshes made into solids. A file
is read once, when it is imported; its solid bodies are kept in the project (as compact binary BREP,
base64), so the project doesn't depend on the file afterwards. The import is a step in the history
like any other.

Surfaces that close up (an IGES file often holds faces, not solids) are stitched into solids. An STL
mesh becomes a solid of its triangles, with flat areas merged back into single faces."""
from __future__ import annotations

import base64
import hashlib
import io
import os
from collections import OrderedDict

FORMATS = {".step": "step", ".stp": "step", ".iges": "iges", ".igs": "iges", ".brep": "brep", ".brp": "brep",
           ".stl": "stl"}
NAMES = "STEP, IGES, BREP or STL files"
_CACHE: OrderedDict = OrderedDict()  # content hash -> shape (decoding is the slow part of a rebuild)
KEEP = 8
MAX_TRIANGLES = 200_000


def read(path: str) -> dict:
    """The `imported` settings of a new import step from a file; raises ValueError if it can't be read
    or holds no solid bodies."""
    base = os.path.basename(path)
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    if fmt is None:
        raise ValueError(f"rCad can't import {base}: only {NAMES}")
    from build123d import Compound
    try:
        shape = {"step": _step, "iges": _iges, "brep": _brep, "stl": _stl}[fmt](path)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"{base} couldn't be read as {fmt.upper()} ({e or type(e).__name__})") from e
    solids = list(shape.solids())
    if not solids:
        solids = _stitched(shape)
    if not solids:
        raise ValueError(f"{base} has no solid bodies (only surfaces that don't close up, or wires)")
    body = solids[0] if len(solids) == 1 else Compound(solids)
    return {"name": base, "format": fmt, "bodies": len(solids), "brep": pack(body)}


def _step(path):
    from build123d import import_step
    return import_step(path)  # OpenCascade converts the file's units to millimetres


def _iges(path):
    from build123d import Shape
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.IGESControl import IGESControl_Reader
    reader = IGESControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise ValueError(f"{os.path.basename(path)} couldn't be read as IGES")
    reader.TransferRoots()  # (in millimetres, whatever the file's units)
    return Shape.cast(reader.OneShape())


def _brep(path):
    from build123d import import_brep
    return import_brep(path)


def _stitched(shape) -> list:
    """Solids made from the faces of `shape` where they close up (each closed shell one solid)."""
    from build123d import Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    faces = list(shape.faces())
    if not faces:
        return []
    sew = BRepBuilderAPI_Sewing(1e-4)
    for f in faces:
        sew.Add(f.wrapped)
    sew.Perform()
    out = []
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    while ex.More():
        shell = TopoDS.Shell(ex.Current())
        ex.Next()
        if not shell.Closed() and not _closed(shell):
            continue
        fix = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(shell).Solid())
        fix.Perform()
        solid = Solid(fix.Solid())
        if solid.is_valid and abs(solid.volume) > 1e-12:
            out.append(solid)
    return out


def _closed(shell) -> bool:
    from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_Shell
    try:
        return BRepCheck_Shell(shell).Closed() == 0  # BRepCheck_NoError
    except Exception:
        return False


def _stl(path):
    """An STL mesh as one solid per closed piece: its triangles joined along their shared edges."""
    import numpy as np
    from build123d import Compound, Solid
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, \
        BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Pnt
    from OCP.RWStl import RWStl
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopoDS import TopoDS, TopoDS_Shell
    base = os.path.basename(path)
    tri = RWStl.ReadFile_s(path)
    if tri is None or tri.NbTriangles() == 0:
        raise ValueError(f"{base} couldn't be read as STL (no triangles)")
    if tri.NbTriangles() > MAX_TRIANGLES:
        raise ValueError(f"{base} has {tri.NbTriangles():,} triangles: more than {MAX_TRIANGLES:,} "
                         "(simplify the mesh first)")
    nodes = np.array([tuple(tri.Node(i).Coord()) for i in range(1, tri.NbNodes() + 1)])
    # the same point written more than once (a plain STL repeats each triangle's corners): one vertex
    key = {}
    same = np.empty(len(nodes), int)
    for i, p in enumerate(np.round(nodes, 6)):
        same[i] = key.setdefault(tuple(p), len(key))
    pts = np.zeros((len(key), 3))
    pts[same] = nodes
    tris = []
    for i in range(1, tri.NbTriangles() + 1):
        a, b, c = (same[k - 1] for k in tri.Triangle(i).Get())
        if len({a, b, c}) == 3:
            tris.append((a, b, c))
    uses: dict = {}
    for a, b, c in tris:
        for e in ((a, b), (b, c), (c, a)):
            k = (min(e), max(e))
            uses[k] = uses.get(k, 0) + 1
    open_edges = sum(1 for n in uses.values() if n == 1)
    if open_edges:
        raise ValueError(f"{base} isn't closed: the mesh has holes ({open_edges} open edges); "
                         "repair it in a mesh tool first")
    if any(n > 2 for n in uses.values()):
        raise ValueError(f"{base} has edges shared by more than two triangles: repair the mesh first")
    vert = [BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex() for p in pts]
    edges = {k: BRepBuilderAPI_MakeEdge(vert[k[0]], vert[k[1]]).Edge() for k in uses}
    builder = BRep_Builder()
    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for a, b, c in tris:
        w = BRepBuilderAPI_MakeWire()
        for e in ((a, b), (b, c), (c, a)):
            edge = edges[(min(e), max(e))]
            w.Add(edge if e[0] < e[1] else TopoDS.Edge(edge.Reversed()))
        f = BRepBuilderAPI_MakeFace(w.Wire(), True)
        if f.IsDone():
            builder.Add(shell, f.Face())
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    if Solid(solid).volume < 0:  # the triangles face inward: turn it right side out
        solid = TopoDS.Solid(solid.Reversed())
    unify = ShapeUpgrade_UnifySameDomain(solid, True, True, True)
    unify.Build()
    out = Compound(Solid(unify.Shape()).solids())
    solids = [s for s in out.solids() if s.volume > 1e-12]
    if not solids:
        raise ValueError(f"{base} doesn't enclose any volume")
    return Compound(solids) if len(solids) > 1 else solids[0]


def pack(shape) -> str:
    from OCP.BinTools import BinTools
    buf = io.BytesIO()
    BinTools.Write_s(shape.wrapped, buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unpack(data: str):
    """The shape stored by pack (cached by content)."""
    key = hashlib.sha1(data.encode("ascii")).hexdigest()
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    from build123d import Shape
    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Shape
    sh = TopoDS_Shape()
    BinTools.Read_s(sh, io.BytesIO(base64.b64decode(data)))
    shape = Shape.cast(sh)
    _CACHE[key] = shape
    while len(_CACHE) > KEEP:
        _CACHE.popitem(last=False)
    return shape


def describe(d: dict) -> str:
    n = d.get("bodies", 1)
    return f"Import {d['name']}" + (f" ({n} bodies)" if n != 1 else "")
