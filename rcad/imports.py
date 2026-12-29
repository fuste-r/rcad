"""Importing parts made elsewhere: STEP, IGES and BREP solids, and STL and 3MF meshes made into solids. A file
is read once, when it is imported; its solid bodies are kept in the project (as compact binary BREP,
base64), so the project doesn't depend on the file afterwards. The import is a step in the history
like any other.

Surfaces that close up (an IGES file often holds faces, not solids) are stitched into solids. A
mesh becomes a solid of its triangles, with flat areas merged back into single faces. What can be
changed about an imported part afterwards is in import_edit."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import os
from collections import OrderedDict

import numpy as np

from . import import_edit, mesh
from .units import MM

FORMATS = {".step": "step", ".stp": "step", ".iges": "iges", ".igs": "iges", ".brep": "brep", ".brp": "brep",
           ".stl": "stl", ".3mf": "3mf"}
NAMES = "STEP, IGES, BREP, STL or 3MF files"
_CACHE: OrderedDict = OrderedDict()  # content hash -> shape (decoding is the slow part of a rebuild)
KEEP = 8
MAX_TRIANGLES = 200_000  # a mesh of more is simplified as it is read
MAX_READ = 3_000_000  # and one of more than this refused


def read(path: str) -> dict:
    """The `imported` settings of a new import step from a file; raises ValueError if it can't be read
    or holds no solid bodies. A mesh's may also hold "simplified" (mm: it had too many triangles),
    "left_out" (how many objects weren't closed) and "parts" (each body's name and colour), which are
    about the reading, not the step: see take_notes."""
    base = os.path.basename(path)
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    if fmt is None:
        raise ValueError(f"rCad can't import {base}: only {NAMES}")
    from build123d import Compound
    notes: dict = {}
    try:
        if fmt in import_edit.MESHES:
            solids, notes = {"stl": _stl, "3mf": _3mf}[fmt](path)
        else:
            shape = {"step": _step, "iges": _iges, "brep": _brep}[fmt](path)
            solids = list(shape.solids()) or _stitched(shape)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"{base} couldn't be read as {fmt.upper()} ({e or type(e).__name__})") from e
    if not solids:
        raise ValueError(f"{base} has no solid bodies (only surfaces that don't close up, or wires)")
    body = solids[0] if len(solids) == 1 else Compound(solids)
    return {"name": base, "format": fmt, "bodies": len(solids), "brep": pack(body), **notes}


def take_notes(d: dict) -> dict:
    """Take what `read` noted about the reading out of a new step's settings."""
    return {k: d.pop(k) for k in ("simplified", "left_out", "parts") if k in d}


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
    from OCP.RWStl import RWStl
    base = os.path.basename(path)
    tri = RWStl.ReadFile_s(path)
    if tri is None or tri.NbTriangles() == 0:
        raise ValueError(f"{base} couldn't be read as STL (no triangles)")
    # (a plain STL repeats each triangle's corners: the same point is made one corner)
    pts, tris = mesh.weld([tri.Node(i).Coord() for i in range(1, tri.NbNodes() + 1)],
                          [tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], first=1)
    why = mesh.problem(tris)
    if why:
        raise ValueError(f"{base} {why}")
    pts, tris, off = _fewer(pts, tris, base, MAX_TRIANGLES)
    solids = mesh.solids(pts, tris)
    if not solids:
        raise ValueError(f"{base} doesn't enclose any volume")
    return solids, {"simplified": off} if off else {}


def _fewer(pts, tris, base: str, most: int):
    """A mesh of too many triangles simplified as little as it takes: (points, triangles, how far off
    in mm it is, 0 when nothing was done)."""
    if len(tris) <= most:
        return pts, tris, 0.0
    size = float(np.linalg.norm(np.ptp(pts, axis=0)))
    if len(tris) <= MAX_READ:
        p, t, off = mesh.simplify(pts, tris, size * 3e-3, target=most)
        if len(t) <= most:
            return p, t, off
    raise ValueError(f"{base} has {len(tris):,} triangles: more than {most:,} (simplify the mesh first)")


@contextlib.contextmanager
def locale_kept():
    """lib3mf sets the whole program's locale to "C" and leaves it so, after which text files read
    without an encoding fail: it is put back."""
    import locale
    was = locale.setlocale(locale.LC_ALL)
    try:
        yield
    finally:
        locale.setlocale(locale.LC_ALL, was)


def _3mf(path):
    """The bodies a 3MF file puts on its plate, where it puts them, in millimetres. Objects that aren't
    parts (supports, a slicer's modifiers) are left out, and so are those whose mesh isn't closed, unless
    none is."""
    import lib3mf
    base = os.path.basename(path)
    with locale_kept():
        wrapper = lib3mf.get_wrapper()
        model = wrapper.CreateModel()
        model.QueryReader("3mf").ReadFromFile(path)
        unit = {"MicroMeter": 1e-3, "MilliMeter": 1.0, "CentiMeter": 10.0, "Inch": 25.4, "Foot": 304.8,
                "Meter": 1000.0}[model.GetUnit().name]
        placed = []  # (name, colour, points, triangles)
        items = model.GetBuildItems()
        while items.MoveNext():
            item = items.GetCurrent()
            _place(wrapper, model, item.GetObjectResource(), _matrix(item.GetObjectTransform()), "", placed)
    if not placed:
        raise ValueError(f"{base} has no parts on its plate")
    good, wrong = [], []
    for name, colour, pts, tris in placed:
        pts, tris = mesh.compact(pts * unit, tris)
        if mesh.problem(tris):  # (some programs repeat the corners, as an STL does)
            pts, tris = mesh.weld(pts, tris)
        why = mesh.problem(tris)
        (wrong if why else good).append((name, why) if why else (name, colour, pts, tris))
    if not good:
        name, why = wrong[0]
        raise ValueError(f"{base}{f': {name}' if name else ''} {why}")
    total = sum(len(g[3]) for g in good)
    solids, parts, off = [], [], 0.0
    for name, colour, pts, tris in good:
        if total > MAX_TRIANGLES:  # each its share
            pts, tris, o = _fewer(pts, tris, base, max(int(MAX_TRIANGLES * len(tris) / total), 4))
            off = max(off, o)
        got = mesh.solids(pts, tris)
        for k, s in enumerate(got):
            label = f"{name} {k + 1}" if name and len(got) > 1 else name
            parts.append({"name": label or None, "color": colour[:3] if colour else None,
                          "alpha": colour[3] if colour else 1.0})
        solids += got
    if not solids:
        raise ValueError(f"{base} doesn't enclose any volume")
    note = {"simplified": off} if off else {}
    if wrong:
        note["left_out"] = len(wrong)
    if any(p["name"] or p["color"] for p in parts):
        note["parts"] = parts
    return solids, note


def _matrix(t):
    """A 3MF transform as a 4x4 matrix (for points as rows: p @ m)."""
    m = np.eye(4)
    m[:, :3] = [list(row) for row in t.Fields]
    return m


def _place(wrapper, model, obj, m, name: str, out: list, depth: int = 0) -> None:
    """Add the meshes of a 3MF object, and of the objects it is put together from, placed by `m`."""
    import lib3mf
    if obj.GetType() != lib3mf.ObjectType.Model or depth > 32:
        return
    name = obj.GetName() or name
    if obj.IsComponentsObject():
        whole = model.GetComponentsObjectByID(obj.GetUniqueResourceID())
        for k in range(whole.GetComponentCount()):
            c = whole.GetComponent(k)
            _place(wrapper, model, c.GetObjectResource(), _matrix(c.GetTransform()) @ m, name, out, depth + 1)
    elif obj.IsMeshObject():
        part = model.GetMeshObjectByID(obj.GetUniqueResourceID())
        pts = np.array([tuple(v.Coordinates) for v in part.GetVertices()], float).reshape(-1, 3)
        tris = np.array([tuple(t.Indices) for t in part.GetTriangleIndices()], np.int64).reshape(-1, 3)
        out.append((name, _colour(wrapper, model, part), pts @ m[:3, :3] + m[3, :3], tris))


def _colour(wrapper, model, part) -> list | None:
    """An object's one colour as [r, g, b, a] (0 to 1); None for none, or many."""
    import lib3mf
    group, which, given = part.GetObjectLevelProperty()
    if not given or not group:
        return None
    kind = model.GetPropertyTypeByID(group)
    if kind == lib3mf.PropertyType.BaseMaterial:
        c = model.GetBaseMaterialGroupByID(group).GetDisplayColor(which)
    elif kind == lib3mf.PropertyType.Colors:
        c = model.GetColorGroupByID(group).GetColor(which)
    else:
        return None
    return [round(float(v), 4) for v in wrapper.ColorToFloatRGBA(c)]


def pack(shape) -> str:
    from OCP.BinTools import BinTools
    buf = io.BytesIO()
    BinTools.Write_s(shape.wrapped, buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def shape_of(d: dict):
    """An import step's part: as it was read, with the step's settings made to it (see import_edit)."""
    e = import_edit.changed(d)
    if not e:
        return unpack(d["brep"])
    return _cached(_key(d["brep"]) + repr(sorted(e.items())),
                   lambda: import_edit.apply(unpack(d["brep"]), import_edit.settings(d)))


def _key(data: str) -> str:
    return hashlib.sha1(data.encode("ascii")).hexdigest()


def _cached(key: str, make):
    if key not in _CACHE:
        shape = make()
        _CACHE[key] = shape
        while len(_CACHE) > KEEP:
            _CACHE.popitem(last=False)
        return shape
    _CACHE.move_to_end(key)
    return _CACHE[key]


def unpack(data: str):
    """The shape stored by pack (cached by content)."""
    def make():
        from build123d import Shape
        from OCP.BinTools import BinTools
        from OCP.TopoDS import TopoDS_Shape
        sh = TopoDS_Shape()
        BinTools.Read_s(sh, io.BytesIO(base64.b64decode(data)))
        return Shape.cast(sh)
    return _cached(_key(data), make)


def describe(d: dict, unit=MM) -> str:
    n = d.get("bodies", 1)
    said = [f"{n} bodies"] if n != 1 else []
    edits = import_edit.describe(d, unit)
    said += [edits] if edits else []
    return f"Import {d['name']}" + (f" ({', '.join(said)})" if said else "")
