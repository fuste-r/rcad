"""Importing parts made elsewhere. A STEP file is read once, when it is imported; its solid bodies
are kept in the project (as compact binary BREP, base64), so the project doesn't depend on the file
afterwards. The import is a step in the history like any other."""
from __future__ import annotations

import base64
import hashlib
import io
import os
from collections import OrderedDict

FORMATS = {".step": "step", ".stp": "step"}
_CACHE: OrderedDict = OrderedDict()  # content hash -> shape (decoding is the slow part of a rebuild)
KEEP = 8


def read(path: str) -> dict:
    """The `imported` settings of a new import step from a file; raises ValueError if it can't be read
    or holds no solid bodies."""
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    if fmt is None:
        raise ValueError(f"rCad can't import {os.path.basename(path)}: only STEP files (.step, .stp)")
    from build123d import Compound, import_step
    try:
        shape = import_step(path)  # OpenCascade converts the file's units to millimetres
    except Exception as e:
        raise ValueError(f"{os.path.basename(path)} couldn't be read as STEP ({e or type(e).__name__})") from e
    solids = list(shape.solids())
    if not solids:
        raise ValueError(f"{os.path.basename(path)} has no solid bodies (only surfaces or wires)")
    body = solids[0] if len(solids) == 1 else Compound(solids)
    return {"name": os.path.basename(path), "format": fmt, "bodies": len(solids), "brep": pack(body)}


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
