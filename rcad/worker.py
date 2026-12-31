"""Rebuilds in a separate process, so the window stays responsive and a long rebuild can be stopped.

OpenCascade holds Python's global lock while it works, so a thread would freeze the window just the
same; and a running OpenCascade call can't be interrupted, only its process ended. The worker keeps
its own cache of the shape after each step, keyed by the content of that step and every step before
it (so a reorder, an edit or an undo all find what is still valid). It sends back what changed on
the features (the faces and edges they found again), the errors, the final shape (as binary BREP)
and its display mesh. Shapes of single steps are fetched on request (to outline a step).
"""
from __future__ import annotations

import faulthandler
import hashlib
import io
import json
import multiprocessing as mp
import time
import traceback

from . import errors

OUTPUTS = ("ref_sigs", "face", "edges", "edge_dirs", "edge_refs", "hole", "pattern", "datum", "thread")  # fields a rebuild updates


# -- shapes as bytes
def shape_bytes(shape) -> bytes | None:
    if shape is None:
        return None
    from OCP.BinTools import BinTools
    buf = io.BytesIO()
    BinTools.Write_s(shape.wrapped, buf)
    return buf.getvalue()


def shape_from_bytes(data: bytes | None):
    if data is None:
        return None
    from build123d import Shape
    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Shape
    sh = TopoDS_Shape()
    BinTools.Read_s(sh, io.BytesIO(data))
    return Shape.cast(sh)


def _key(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode() if isinstance(p, str) else json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\0")
    return h.hexdigest()


def _trust(f) -> str:
    """A script step's result depends on whether it may run (and the variables, in the chain)."""
    if f.kind != "script" or not f.script:
        return ""
    from . import script_step
    return "trusted" if script_step.is_trusted(f.script.get("code", "")) else "untrusted"


# -- the rebuild (in the worker process; also callable directly)
class Builder:
    """Replays documents with a cache of every step's result, keyed by content."""

    def __init__(self):
        self.cache: dict[str, dict] = {}  # step key -> {"part", "error", "post", "extra", "id", "changed"}
        self._recent: list[set] = []  # entry ids used by the last two rebuilds (kept; others dropped)
        self._sent: list[tuple] = []  # the last few parts sent, and their bytes
        self.applied = 0  # how many steps were computed (not taken from the cache) in the last rebuild

    def rebuild(self, d: dict) -> dict:
        from .kernel import Document, Feature, mesh_arrays
        from . import script_step
        doc = Document.from_dict(d, rebuild=False)
        script_step.TRUSTED.clear()  # (the scripts the window has agreed to run, sent with each rebuild)
        script_step.TRUSTED.update(d.get("trusted_scripts", []))
        chain = _key("rcad", doc.variables)
        part, errors, posts, extras, keys, changed, used = None, {}, [], [], [], [], set()
        doc.errors, doc._shapes = errors, []  # a pattern reads the steps before it from these
        self.applied = 0
        for i, f in enumerate(doc.features[:doc.applied]):
            pre = _key(chain, f.to_dict(), _trust(f))
            e = self.cache.get(pre)
            if e is None:
                self.applied += 1
                try:
                    new = doc._apply(part, f)
                    err = None
                except Exception as ex:  # reported on the step, which is then skipped
                    new, err = part, str(ex) or type(ex).__name__
                e = {"part": new, "error": err, "post": f.to_dict(), "extra": {"resolved_cut": f.resolved_cut},
                     "id": pre, "changed": new is not part and err is None}
                self.cache[pre] = e
                self.cache[_key(chain, e["post"], _trust(f))] = e  # the same step as sent back next time
            if e["error"]:
                errors[i] = e["error"]
            part, chain = e["part"], e["id"]
            doc._shapes.append(part)
            posts.append(e["post"])
            extras.append(e["extra"])
            keys.append(e["id"])
            if f.kind == "sketch":  # (from the cache: where its face or plane has taken it)
                doc.features[i] = Feature.from_dict(e["post"])
            changed.append(e["changed"])
            used.add(e["id"])
        self._recent = (self._recent + [used])[-2:]
        keep = set().union(*self._recent)
        self.cache = {k: e for k, e in self.cache.items() if e["id"] in keep}
        return {"posts": posts, "extras": extras, "errors": errors, "keys": keys, "changed": changed,
                "part": self._bytes(part), "mesh": mesh_arrays(part) if part is not None else None}

    def _bytes(self, part) -> bytes | None:
        """The part as bytes: the very same ones for the same part, so the window can tell (written again,
        they'd have the triangles it has been given since)."""
        for known, data in self._sent:
            if known is part:
                return data
        data = shape_bytes(part)
        self._sent = [(part, data)] + self._sent[:2]
        return data

    def shapes(self, keys: list) -> list:
        return [shape_bytes(self.cache[k]["part"]) if k in self.cache else None for k in keys]


def _serve(conn, trace: str | None = None):
    """trace: a file for what goes wrong here, a crash too (see errors)."""
    log = open(trace, "w", encoding="utf-8") if trace else None
    if log is not None:
        faulthandler.enable(log)
    builder = Builder()
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        kind = msg[0]
        try:  # (each answer says what it answers: the app never takes one for the other)
            if kind == "rebuild":
                if msg[2]:
                    time.sleep(msg[2])  # tests: a slow rebuild, to stop
                conn.send(("ok", "rebuild", builder.rebuild(msg[1])))
            elif kind == "shapes":
                conn.send(("ok", "shapes", builder.shapes(msg[1])))
            elif kind == "quit":
                return
        except Exception as ex:  # the worker itself went wrong: say so, the app rebuilds in-process
            if log is not None:
                traceback.print_exc(file=log)
                log.flush()
            conn.send(("fail", kind, f"{type(ex).__name__}: {ex}"))


# -- the app's side
class RebuildWorker:
    """The worker process, started on first use and again after it is stopped."""

    def __init__(self):
        self._proc = None
        self._conn = None
        self.delay = 0.0  # tests: seconds each rebuild waits first
        self.rebuilding = False  # a rebuild was sent and its answer hasn't been taken yet

    def start(self):
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn")  # never fork a process that runs Qt and OpenGL
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, errors.rebuild_file()), daemon=True, name="rcad-rebuild")
        self._proc.start()
        child.close()

    def submit(self, d: dict):
        self.start()
        self._conn.send(("rebuild", d, self.delay))
        self.rebuilding = True

    def poll(self):
        """None while working; then ("ok", result) or ("fail", message) (also if the process died).
        An answer to anything else (a late one to `shapes`) is passed over."""
        try:
            while self._conn.poll():
                status, kind, data = self._conn.recv()
                if kind == "rebuild":
                    self.rebuilding = False
                    return (status, data)
        except (EOFError, OSError):
            self.rebuilding = False
            return ("fail", "the rebuild process ended")
        if not self._proc.is_alive():
            self.rebuilding = False
            return ("fail", "the rebuild process ended")
        return None

    def shapes(self, keys: list, timeout: float = 30.0) -> list:
        """The shapes after the steps with these keys (None for any no longer cached, or while a
        rebuild is under way: its answer must be left for it)."""
        if self.rebuilding:
            return [None] * len(keys)
        self.start()
        self._conn.send(("shapes", keys))
        end = time.monotonic() + timeout
        while self._conn.poll(max(end - time.monotonic(), 0.0)):
            status, kind, data = self._conn.recv()
            if kind == "shapes":
                return [shape_from_bytes(b) for b in data] if status == "ok" else [None] * len(keys)
        return [None] * len(keys)

    def stop(self):
        """End the process now (whatever it is doing); the next request starts a new one."""
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(5)
        if self._conn is not None:
            self._conn.close()
        self._proc = self._conn = None
        self.rebuilding = False
        errors.forget_rebuild_file()

    def close(self):
        if self._proc is not None and self._proc.is_alive():
            try:
                self._conn.send(("quit",))
            except OSError:
                pass
            self._proc.join(2)
        self.stop()


def _follow_projection(sk, d: dict) -> None:
    """A sketch with projected edges, moved by the rebuild to where they are now: take its points and
    circle sizes (unless the sketch has changed shape in the meantime)."""
    if not d.get("projected") or not sk.projected:
        return
    same = (len(d["points"]) == len(sk.points) and [tuple(x) for x in d["lines"]] == list(sk.lines)
            and [tuple(x) for x in d["arcs"]] == list(sk.arcs) and len(d["circles"]) == len(sk.circles))
    if same:
        sk.points = [list(p) for p in d["points"]]
        sk.circles = [tuple(c) for c in d["circles"]]
        sk.projected = [{"sig": pr["sig"], "item": list(pr["item"])} for pr in d["projected"]]


def apply_result(doc, r: dict) -> None:
    """Put a worker's rebuild into the app's document: what the steps found, errors, shape, mesh."""
    from .kernel import Feature, mesh_from_arrays
    from .sketch import SketchPlane
    for f, post, extra in zip(doc.features, r["posts"], r["extras"]):
        if f.kind == "sketch":
            if (f.datum_ref >= 0 or f.ref_sigs) and "sketch" in post:  # on a plane or face: where that is now
                f.ref_sigs = list(post.get("ref_sigs", []))
                p = post["sketch"]["plane"]
                f.sketch.plane = SketchPlane(tuple(p["origin"]), tuple(p["xdir"]), tuple(p["normal"]))
            _follow_projection(f.sketch, post.get("sketch") or {})
            continue
        g = Feature.from_dict({k: v for k, v in post.items() if k != "sketch"})
        for name in OUTPUTS:
            setattr(f, name, getattr(g, name))
        f.resolved_cut = extra["resolved_cut"]
    doc.errors = {int(i): m for i, m in r["errors"].items()}
    if doc.part is None or doc.mesh is None or getattr(doc, "_part_bytes", None) != r["part"]:
        doc.part = shape_from_bytes(r["part"])
        doc.mesh = mesh_from_arrays(r["mesh"], doc.part) if doc.part is not None else None
        doc._part_bytes = r["part"]  # (the same part again, a step having failed or changed nothing: kept as it is)
    doc._outlines = {}
