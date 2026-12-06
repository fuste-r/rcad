"""Script steps: a history step whose shape a short Python script makes, run again on every rebuild
with the project's variables at hand, so it follows them like any other step.

The script sees build123d as `bd` (and `np`, `math`), each variable by its name (mm, or degrees for an
angle), all of them as `params`, and the model so far as `part` (None before the first body). It sets
`result` to the shape it makes:

    # a row of pegs, as many as `count` says, `pitch` apart
    pegs = [bd.Pos(i * pitch, 0, 0) * bd.Cylinder(2, 6) for i in range(int(count))]
    result = bd.Compound(pegs)

The step then adds `result` as a body of its own ("new"), joins it to the model ("add") or cuts it from
the model ("cut").

A script can do whatever a program on this computer can, so one that came with a project file is only
run once it is agreed to (`trust`); one written here is agreed to as it is written. What has been
agreed to is kept for this run of rCad only, never in the file, by each script's SHA-256."""
from __future__ import annotations

import hashlib
import math
import re
import traceback

import numpy as np

OPS = [("new", "New body"), ("add", "Add"), ("cut", "Cut")]
TEMPLATE = """# The variables are here by their names (mm, or degrees for an angle), all of them as `params`;
# `part` is the model so far, `bd` is build123d. Set `result` to the shape this step makes.
result = bd.Box(20, 20, 10)
"""
TRUSTED: set[str] = set()  # the SHA-256 of each script agreed to run (in this process)


def key(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def trust(code: str):
    TRUSTED.add(key(code))


def is_trusted(code: str) -> bool:
    return key(code) in TRUSTED


def forget():
    """Another project: its scripts are asked about again."""
    TRUSTED.clear()


def new_script(code: str = TEMPLATE, op: str = "new") -> dict:
    return {"code": code, "op": op if op in dict(OPS) else "new"}


class ScriptError(ValueError):
    """What went wrong in a script, with the line it went wrong on."""


def run(code: str, variables: dict, part=None):
    """The shape the script makes (its `result`), with the variables given. Raises ScriptError."""
    import build123d as bd

    ns = {"bd": bd, "np": np, "math": math, "params": dict(variables), "part": part, "result": None,
          "__name__": "rcad_script"}
    ns.update({k: v for k, v in variables.items() if k.isidentifier()})
    try:
        exec(compile(code, "<script step>", "exec"), ns)
    except SyntaxError as e:
        raise ScriptError(f"line {e.lineno}: {e.msg}") from e
    except Exception as e:
        line = next((fr.lineno for fr in reversed(traceback.extract_tb(e.__traceback__))
                     if fr.filename == "<script step>"), None)
        where = f"line {line}: " if line else ""
        raise ScriptError(f"{where}{type(e).__name__}: {e}") from e
    shape = ns.get("result")
    if shape is None:
        raise ScriptError("the script didn't set `result` to a shape")
    if isinstance(shape, (list, tuple)):
        shape = bd.Compound([s for s in shape])
    if not hasattr(shape, "solids") or not shape.solids():
        raise ScriptError("`result` has no solid in it (a build123d Box, Cylinder, extrude…)")
    return shape


def names_used(code: str, variables) -> list[str]:
    """The variables the script names (by its words, outside comments and strings at worst counted)."""
    words = set(re.findall(r"[A-Za-z_]\w*", "\n".join(line.split("#", 1)[0] for line in code.splitlines())))
    used = [n for n in variables if n in words]
    if "params" in words:  # (params["width"], say)
        used += [n for n in variables if n not in used and re.search(r"""params\s*\[\s*['"]%s['"]""" % re.escape(n),
                                                                      code)]
    return used


def describe(script: dict, name: str = "") -> str:
    lines = [ln for ln in script.get("code", "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    op = dict(OPS).get(script.get("op", "new"), "New body").lower()
    return f"Script, {len(lines)} line{'s' if len(lines) != 1 else ''} ({op})"
