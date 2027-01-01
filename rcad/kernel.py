"""Feature history, rebuild, tessellation with face/edge reference data, and project files."""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field

import numpy as np
from build123d import (Axis, Compound, Edge, Face, GeomType, Helix, Keep, Kind, Location, Plane, Shape, Solid, Vector, Wire,
                       export_step,
                       export_stl, loft, offset)

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
from OCP.GeomAbs import GeomAbs_Intersection
from OCP.BRepOffsetAPI import BRepOffsetAPI_DraftAngle
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

from . import construction, holes, imports, muted_lines, patterns, projection, refs, ribs, script_step, shape_cache, sketch_face, threads
from .sketch import Sketch, SketchPlane
from .units import MM, UNITS, Unit

FORMAT_VERSION = 1
KEPT_TO = ("extrude", "revolve", "sweep", "loft", "hole")  # steps that can be kept to some bodies
KINDS = ("sketch", "extrude", "revolve", "sweep", "loft", "pushpull", "fillet", "chamfer", "move", "mirror", "split", "combine",
         "hole", "shell", "thicken", "offset_face", "thread", "delete_face", "pattern", "plane", "axis", "import",
         "tilt_face", "flush_face", "slide_face", "curve_face", "component", "joint", "sheet",
         "script", "rib", "lettering")
JOINTS = {"fixed": "Fixed", "hinge": "Hinge", "slider": "Slider", "cylindrical": "Cylindrical", "mate": "Mate"}
# a joint that follows another (joint["couple"]): its turn or slide worked out from the other's
COUPLINGS = {"gear": "Geared to", "rack": "Rack and pinion with", "screw": "Screw"}


@dataclass
class Feature:
    kind: str
    name: str = ""
    sketch: Sketch | None = None  # kind == "sketch"
    sketch_ref: int = -1  # kind == "extrude": index of the sketch feature
    value: float = 0.0  # extrude/pushpull distance, fillet radius, chamfer length
    cut: bool = False
    face: tuple | None = None  # pushpull: (center xyz, normal xyz) of the picked planar face
    edges: list = field(default_factory=list)  # fillet/chamfer: midpoints of picked edges
    visible: bool = True  # layer toggle: sketches show/hide curves, other features are suppressed when off
    profiles: list | None = None  # extrude: points inside the sketch regions to use; None = all regions
    auto: bool = False  # extrude: cut when the extrusion mostly lies inside the body, otherwise add
    resolved_cut: bool | None = field(default=None, compare=False, repr=False)  # last auto decision
    version: int = 0  # incremented on edit to enable shape caching
    result_edges: list = field(default_factory=list, repr=False)  # fillet: mids of the rounded edges it created
    edge_dirs: list = field(default_factory=list, repr=False)  # fillet: aligned unit directions; None for curved edges
    edge_refs: list = field(default_factory=list, repr=False)  # fillet: sampled picked-edge paths, one per edge
    axis: str = "v"  # revolve: sketch-local axis, "u" or "v"
    path_ref: int = -1  # sweep: sketch feature containing the path
    section_refs: list = field(default_factory=list)  # loft: ordered sketch section feature indices
    ref_sigs: list = field(default_factory=list, repr=False)  # pushpull: [face signature]; fillet/chamfer: one per edge
    # move/mirror: ref_sigs holds one body signature per body moved; extrude, revolve, sweep, loft, hole (after
    # its face): the only bodies it joins or cuts (none: whichever it meets); sketch: the face it is on, if it
    # moves with one (see sketch_face)
    offset: tuple = (0.0, 0.0, 0.0)  # move: translation in mm
    angle: float = 0.0  # move: rotation in degrees about rot_axis through the body's centre
    rot_axis: str = "z"  # move: "x" | "y" | "z"
    plane: str = "YZ"  # mirror: "YZ" | "XZ" | "XY"; `value` is the plane's offset along its normal
    copy: bool = False  # move/mirror: keep the original body too
    thread: dict | None = None  # thread: its settings (see threads.new_thread); `value` is the length, 0: all
    hole: dict | None = None  # hole: its settings (see holes.new_hole); `face` is (centre, normal) on its face
    pattern: dict | None = None  # pattern: its settings (see patterns.new_pattern); section_refs: the steps it repeats
    datum: dict | None = None  # plane/axis: its settings and where it is (see construction)
    imported: dict | None = None  # import: the file's name and bodies (see imports.read)
    datum_ref: int = -1  # the plane step a sketch (or plane) is on; the axis step a pattern or revolve uses
    taper: float = 0.0  # extrude: degrees the sides lean in toward the far end (< 0: out)
    flip: bool = False  # extrude: the other way from the sketch's plane (`value` keeps its sign, and its formula)
    through: bool = False  # extrude that cuts: past everything on that side, however thick (`value` waits)
    pitch: float = 0.0  # revolve: travel along the axis per turn (mm; < 0: back along it); then angles past 360°
    keep: str = "both"  # split: "both" pieces, or only the one "above" or "below" the plane (along its normal)
    new_body: bool = False  # extrude/revolve: a body of its own, kept apart even where it overlaps others
    op: str = "union"  # combine: "union", "subtract" (the rest from the first body) or "intersect"; `copy` keeps the tools
    folder: str = ""  # the history folder it is in (a key of Document.folders), "" for none
    # sizes typed with variables, kept so they follow them: {attribute: [text, "length" | "angle"]}
    exprs: dict = field(default_factory=dict)
    hidden: bool = False  # plane/axis: not shown in the view (it still applies; `visible` switches it off)
    # joint: {"type": a JOINTS key, "parent": body signature or None, limits "lo_angle", "hi_angle",
    # "lo_value", "hi_value" (each None: free), mate: "on": "face" | "axis" and "facing": "against" |
    # "flush" (faces) or "same" | "opposite" (axes)}; its body is ref_sigs[0] (a mate: then its face
    # or axis (a round face or an edge) and the one it goes on), its axis construction axis
    # datum_ref; it turns `angle` and slides `value` (a mate: spins `angle` and stands `value` off).
    # Coupled ("couple": a COUPLINGS key, "follows": the joint step it follows, "ratio"): "gear" turns
    # ratio × that joint's turn (−: the other way); "rack" slides ratio mm for each turn of it (or turns
    # once for each ratio mm it slides); "screw" (cylindrical, follows nothing) slides ratio mm a turn
    joint: dict | None = None
    sheet: dict | None = None  # sheet: thickness, bend radius, K-factor and flanges (see sheet_metal); sketch_ref
    script: dict | None = None  # script: its Python "code" and "op" ("new", "add" or "cut"; see script_step)
    lettering: dict | None = None  # lettering: its text, size, depth, raised or cut (see ribs); ref_sigs: its face

    def body_sigs(self) -> list[dict]:
        """The signatures of the bodies it is about (or is kept to)."""
        return [g for g in self.ref_sigs if g.get("kind", "body") == "body"]

    def _only(self) -> str:
        n = len(self.body_sigs())
        return f", {n} {'body' if n == 1 else 'bodies'} only" if n and not self.new_body else ""

    def label(self, unit: Unit = MM) -> str:
        if self.kind == "sketch":
            return f"{self.name} [{self.sketch.status}]"
        if self.kind == "extrude":
            part = f", {len(self.profiles)} region(s)" if self.profiles is not None else ""
            cut = self.resolved_cut if self.auto and self.resolved_cut is not None else self.cut
            mode = " auto" if self.auto else ""
            if self.new_body:
                cut, mode = False, " new body"
            taper = f", taper {self.taper:g}°" if self.taper else ""
            size = "through all" if self.through and cut else unit.fmt(self.value)
            return f"{'Cut' if cut else 'Extrude'}{mode} ({size}{taper}{part}{self._only()}) of #{self.sketch_ref}"
        if self.kind == "revolve":
            mode = "Cut" if self.cut else "Revolve new body" if self.new_body else "Revolve"
            part = f", {len(self.profiles)} region(s)" if self.profiles is not None else ""
            axis = f"axis #{self.datum_ref}" if self.datum_ref >= 0 else f"{self.axis.upper()} axis"
            pitch = f", pitch {unit.fmt(self.pitch)}" if self.pitch else ""
            return f"{mode} ({self.value:g} deg, {axis}{pitch}{part}{self._only()}) of #{self.sketch_ref}"
        if self.kind == "sweep":
            return f"{'Cut' if self.cut else 'Sweep'} #{self.sketch_ref} along #{self.path_ref}{self._only()}"
        if self.kind == "loft":
            return f"{'Cut' if self.cut else 'Loft'} x{len(self.section_refs)} sections{self._only()}"
        if self.kind == "pushpull":
            return f"Push/Pull {'+' if self.value >= 0 else '-'}{unit.fmt(abs(self.value))}"
        if self.kind == "move":
            parts = [f"{'Copy' if self.copy else 'Move'} {', '.join(unit.fmt(v) for v in self.offset)}"]
            if self.angle:
                about = f"axis #{self.datum_ref}" if self.rot_axis == "ref" else self.rot_axis.upper()
                parts.append(f"{self.angle:g} deg about {about}")
            return " ".join(parts) + f" x{len(self.ref_sigs)}"
        if self.kind == "thread" and self.thread:
            return threads.describe(self.thread, self.value, unit)
        if self.kind == "hole" and self.hole:
            return holes.describe(self.hole) + self._only()
        if self.kind == "component" and self.imported and self.imported.get("format") == "library":
            from .library import KINDS as PARTS
            spec = self.imported.get("library") or {}
            moved = any(abs(v) > 1e-9 for v in self.offset) or abs(self.angle) > 1e-12
            return PARTS.get(spec.get("kind"), "Standard part") + (", moved" if moved else "")
        if self.kind == "component" and self.imported:
            turn = f", {self.angle:g} deg about {self.rot_axis.upper()}" if self.angle else ""
            return f"Component {self.imported.get('name', '')} at {', '.join(unit.fmt(v) for v in self.offset)}{turn}"
        if self.kind == "script" and self.script:
            return script_step.describe(self.script)
        if self.kind == "rib":
            return f"Rib {unit.fmt(self.value)} thick of #{self.sketch_ref}"
        if self.kind == "lettering" and self.lettering:
            return ribs.describe(self.lettering, unit)
        if self.kind == "sheet" and self.sheet:
            n = len(self.sheet.get("flanges", []))
            flanges = f", {n} flange{'s' if n != 1 else ''}" if n else ""
            return (f"Sheet metal ({unit.fmt(float(self.sheet.get('t', 0)))} thick, bend R"
                    f"{unit.fmt(float(self.sheet.get('r', 0)))}{flanges}) of #{self.sketch_ref}")
        if self.kind == "joint" and self.joint:
            kind = self.joint.get("type", "fixed")
            parts = [JOINTS.get(kind, kind.title())]
            if kind in ("hinge", "cylindrical"):
                parts.append(f"{self.angle:g} deg")
            if kind in ("slider", "cylindrical"):
                parts.append(unit.fmt(self.value))
            couple = self.joint.get("couple")
            if couple in COUPLINGS:
                ratio = float(self.joint.get("ratio", 1.0))
                if couple == "screw":
                    parts.append(f"screw, {unit.fmt(ratio)} a turn")
                else:
                    how = f"× {ratio:g}" if couple == "gear" else f"{unit.fmt(ratio)} a turn"
                    parts.append(f"{COUPLINGS[couple].lower()} #{self.joint.get('follows')} ({how})")
            if kind == "mate" and self.joint.get("on") == "axis":
                parts.append("on an axis" + (", turned round" if self.joint.get("facing") == "opposite" else ""))
                if self.value:
                    parts.append(f"{unit.fmt(self.value)} along")
                if self.angle:
                    parts.append(f"turned {self.angle:g} deg")
            elif kind == "mate":
                parts.append("flush" if self.joint.get("facing") == "flush" else "face to face")
                if self.value:
                    parts.append(f"{unit.fmt(self.value)} apart")
                if self.angle:
                    parts.append(f"turned {self.angle:g} deg")
            on = " on a body" if self.joint.get("parent") else ""
            return f"Joint: {' '.join(parts)}{on}"
        if self.kind == "import" and self.imported:
            return imports.describe(self.imported, unit)
        if self.kind in ("plane", "axis") and self.datum:
            return construction.describe(self.datum, unit)
        if self.kind == "pattern" and self.pattern:
            return patterns.describe(self.pattern, self.section_refs, unit, self.datum_ref)
        if self.kind == "shell":
            side = "inside" if self.value > 0 else "outside"
            return f"Shell {unit.fmt(abs(self.value))} {side}, {len(self.ref_sigs)} open face(s)"
        if self.kind == "delete_face":
            return f"Delete face x{len(self.ref_sigs)}"
        if self.kind == "tilt_face":
            if self.datum_ref >= 0:
                return f"Turn face {self.value:+g} deg about axis #{self.datum_ref}"
            return f"Tilt face {'out' if self.value >= 0 else 'in'} {abs(self.value):g} deg"
        if self.kind == "flush_face":
            to = f"plane #{self.datum_ref}" if self.datum_ref >= 0 else "a face"
            gap = f", {unit.fmt(self.value)} off" if self.value else ""
            return f"Flush face with {to}{gap}"
        if self.kind == "slide_face":
            return f"Slide face {unit.fmt(self.offset[0])}, {unit.fmt(self.offset[1])}"
        if self.kind == "curve_face":
            shape = "dome" if self.axis == "ball" else "barrel"
            way = "out" if self.value >= 0 else "in"
            return f"Curve face ({shape} {way}, R {unit.fmt(abs(self.value))})"
        if self.kind == "offset_face":
            return f"Offset face {'+' if self.value >= 0 else '-'}{unit.fmt(abs(self.value))} x{len(self.ref_sigs)}"
        if self.kind == "thicken":
            way = "out" if self.value > 0 else "in"
            return f"Thicken {way} {unit.fmt(abs(self.value))} x{len(self.ref_sigs)}"
        if self.kind == "combine":
            n = sum(1 for g in self.ref_sigs if g.get("kind", "body") == "body")
            keep = ("" if not self.copy or self.op == "union" else
                    " (keep originals)" if self.op == "intersect" else " (keep tools)")
            if self.op == "subtract":
                return f"Subtract {n - 1} from a body{keep}"
            return f"{self.op.title()} x{n}{keep}"
        if self.kind in ("mirror", "split"):
            across = (f"plane #{self.datum_ref}" if self.plane == "ref" else "a face" if self.plane == "face"
                      else f"{self.plane} at {unit.fmt(self.value)}")
            n = sum(1 for g in self.ref_sigs if g.get("kind") == "body")
            if self.kind == "split":
                keep = "" if self.keep == "both" else f", keep {self.keep}"
                return f"Split by {across}{keep} x{n}"
            return f"Mirror {across}{' (copy)' if self.copy else ''} x{n}"
        return f"{self.kind.title()} {unit.fmt(self.value)} x{len(self.edges)}"

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "name": self.name, "sketch_ref": self.sketch_ref, "value": self.value,
             "cut": self.cut, "face": self.face, "edges": [list(e) for e in self.edges], "visible": self.visible,
             "profiles": self.profiles,             "auto": self.auto, "result_edges": [list(e) for e in self.result_edges],
             "axis": self.axis,
             "path_ref": self.path_ref, "section_refs": self.section_refs,
             "edge_dirs": [list(d) if d is not None else None for d in self.edge_dirs],
             "edge_refs": [[list(point) for point in path] if path is not None else None
                           for path in self.edge_refs],
             "ref_sigs": self.ref_sigs, "offset": list(self.offset), "angle": self.angle,
             "rot_axis": self.rot_axis, "plane": self.plane, "copy": self.copy}
        if self.hole is not None:
            d["hole"] = self.hole
        if self.thread is not None:
            d["thread"] = self.thread
        if self.pattern is not None:
            d["pattern"] = self.pattern
        if self.datum is not None:
            d["datum"] = self.datum
        if self.imported is not None:
            d["imported"] = self.imported
        if self.joint is not None:
            d["joint"] = self.joint
        if self.sheet is not None:
            d["sheet"] = self.sheet
        if self.script is not None:
            d["script"] = self.script
        if self.lettering is not None:
            d["lettering"] = self.lettering
        if self.datum_ref >= 0:
            d["datum_ref"] = self.datum_ref
        if self.taper:
            d["taper"] = self.taper
        if self.flip:
            d["flip"] = True
        if self.through:
            d["through"] = True
        if self.pitch:
            d["pitch"] = self.pitch
        if self.keep != "both":
            d["keep"] = self.keep
        if self.kind == "combine":
            d["op"] = self.op
        if self.new_body:
            d["new_body"] = True
        if self.folder:
            d["folder"] = self.folder
        if self.exprs:
            d["exprs"] = {k: list(v) for k, v in self.exprs.items()}
        if self.hidden:
            d["hidden"] = True
        # a copy, not the feature's own lists and dicts: a rebuild updates those in place as the step
        # follows what it was picked on, and an undo snapshot must keep them as they were
        d = copy.deepcopy(d)
        if self.sketch:
            d["sketch"] = self.sketch.to_dict()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Feature":
        if d["kind"] not in KINDS:
            raise ValueError(f"unknown feature kind {d['kind']!r}")
        return Feature(d["kind"], d.get("name", ""), Sketch.from_dict(d["sketch"]) if "sketch" in d else None,
                       d.get("sketch_ref", -1), d.get("value", 0.0), d.get("cut", False),
                       tuple(map(tuple, d["face"])) if d.get("face") else None,
                       [tuple(e) for e in d.get("edges", [])], d.get("visible", True), d.get("profiles"),
                       d.get("auto", False), result_edges=[tuple(e) for e in d.get("result_edges", [])],
                       edge_dirs=[tuple(direction) if direction is not None else None
                                  for direction in d.get("edge_dirs", [])],
                       edge_refs=[[tuple(point) for point in path] if path is not None else None
                                  for path in d.get("edge_refs", [])], axis=d.get("axis", "v"),
                       path_ref=d.get("path_ref", -1), section_refs=list(d.get("section_refs", [])),
                       ref_sigs=list(d.get("ref_sigs", [])),
                       offset=tuple(map(float, d.get("offset", (0.0, 0.0, 0.0)))), angle=d.get("angle", 0.0),
                       rot_axis=d.get("rot_axis", "z"), plane=d.get("plane", "YZ"), copy=d.get("copy", False),
                       hole=d.get("hole"), pattern=d.get("pattern"), datum=d.get("datum"),
                       datum_ref=d.get("datum_ref", -1), imported=d.get("imported"), taper=float(d.get("taper", 0.0)),
                       flip=bool(d.get("flip", False)), through=bool(d.get("through", False)), pitch=float(d.get("pitch", 0.0)),
                       keep=d.get("keep", "both"), op=d.get("op", "union"), thread=d.get("thread"),
                       new_body=bool(d.get("new_body", False)), folder=str(d.get("folder") or ""),
                       exprs={k: list(v) for k, v in (d.get("exprs") or {}).items()},
                       hidden=bool(d.get("hidden", False)), joint=d.get("joint"), sheet=d.get("sheet"),
                       script=_script(d.get("script")), lettering=_lettering(d.get("lettering")))


def _lettering(d):
    """A lettering step's settings from a file (anything missing at its default)."""
    if not isinstance(d, dict):
        return None
    return {**ribs.new_lettering(), **{k: v for k, v in d.items() if k in ribs.new_lettering()}}


def _script(d):
    """A script step's settings from a file (its code a string, its op one of script_step.OPS)."""
    if not isinstance(d, dict) or not isinstance(d.get("code"), str):
        return None
    return script_step.new_script(d["code"], d.get("op", "new"))


def pivot_edge(face, near=None):
    """The straight edge of `face` nearest point `near` (its middle), or the longest one; None if
    the face has no straight edge."""
    lines = [e for e in face.edges() if e.geom_type == GeomType.LINE]
    if not lines:
        return None
    if near is None:
        return max(lines, key=lambda e: e.length)
    p = np.asarray(near, float)
    return min(lines, key=lambda e: float(np.linalg.norm(np.asarray(_vec(e @ 0.5), float) - p)))


def _round_room(face, value: float):
    """Raise if moving a round face (a cylinder, sphere or torus) `value` out of its body would
    shrink its radius to nothing (OpenCascade would turn it inside out rather than fail)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    kind = face.geom_type
    if kind not in (GeomType.CYLINDER, GeomType.SPHERE, GeomType.TORUS):
        return
    surf = BRepAdaptor_Surface(face.wrapped)
    p = np.asarray(tuple(face.position_at(0.5, 0.5)), float)
    n = np.asarray(tuple(face.normal_at(Vector(*p))), float)
    if kind == GeomType.CYLINDER:
        ax = surf.Cylinder().Axis()
        o, d = ax.Location(), ax.Direction()
        o, d = np.array([o.X(), o.Y(), o.Z()]), np.array([d.X(), d.Y(), d.Z()])
        q, r = o + ((p - o) @ d) * d, surf.Cylinder().Radius()
    elif kind == GeomType.SPHERE:
        c = surf.Sphere().Location()
        q, r = np.array([c.X(), c.Y(), c.Z()]), surf.Sphere().Radius()
    else:
        t = surf.Torus()
        ax = t.Axis()
        o, d = ax.Location(), ax.Direction()
        o, d = np.array([o.X(), o.Y(), o.Z()]), np.array([d.X(), d.Y(), d.Z()])
        flat = (p - o) - ((p - o) @ d) * d
        q, r = o + flat / max(np.linalg.norm(flat), 1e-12) * t.MajorRadius(), t.MinorRadius()
    bulges = float(n @ (p - q)) > 0  # its body is inside the curve (a rod) rather than round it (a hole)
    if (r + value if bulges else r - value) <= 1e-6:
        raise ValueError(f"moving that face {'in' if value < 0 else 'out'} by {abs(value):g} mm would shrink its "
                         f"radius ({r:g} mm) to nothing")


MAX_TURNS = 100  # the most turns a revolve with a pitch makes


def _helical(face, axis: Axis, angle: float, pitch: float):
    """`face` (in a plane through `axis`) turned `angle` degrees about the axis while it travels
    `pitch` along it per turn: a spring, a coil or a thread. Swept a turn at a time (long helical
    sweeps make OpenCascade's booleans unreliable) and joined."""
    o, d = np.asarray(tuple(axis.position), float), np.asarray(tuple(axis.direction), float)
    c = np.asarray(tuple(face.center()), float)
    out = (c - o) - ((c - o) @ d) * d  # from the axis toward the profile
    r = float(np.linalg.norm(out))
    if r < 1e-6:
        raise ValueError("the profile must lie to one side of the axis")
    z = d if pitch > 0 else -d
    frame = Plane(origin=tuple(o), x_dir=tuple(out / r), z_dir=tuple(z))
    local = frame.to_local_coords(face)
    box = local.bounding_box()
    if box.min.X < -1e-6:
        raise ValueError("the profile crosses the axis")
    p = abs(pitch)
    if abs(angle) > 360 and box.max.Z - box.min.Z > p - 1e-6:
        raise ValueError(f"the profile is {box.max.Z - box.min.Z:g} mm along the axis, more than the pitch: "
                         "the turns would run into each other")
    lefthand = (angle > 0) != (pitch > 0)  # turning the right way round z (which follows the travel) or not
    pieces, done, k = [], abs(angle) / 360, 0
    while k < done - 1e-9:
        frac = min(1.0, done - k)
        h = Helix(p, p * frac, r, center=(0, 0, k * p), lefthand=lefthand)
        pieces.append(Solid.sweep(local.moved(Location((0, 0, k * p))), h, is_frenet=True))
        k += 1
    solid = pieces[0] if len(pieces) == 1 else pieces[0].fuse(*pieces[1:]).clean()
    solids = solid.solids()
    if len(solids) != 1 or not solids[0].is_valid:
        raise ValueError("the turns didn't join into one solid")
    return frame.from_local_coords(solids[0])


@dataclass
class FaceInfo:
    center: np.ndarray
    normal: np.ndarray | None  # None for non-planar faces


@dataclass
class EdgeInfo:
    mid: np.ndarray
    polyline: np.ndarray


@dataclass
class MeshData:
    verts: np.ndarray  # (N,3) float32
    tris: np.ndarray  # (M,3) uint32 into verts
    tri_face: np.ndarray  # (M,) index into faces per triangle
    faces: list[FaceInfo]
    edges: list[EdgeInfo]
    shape: Shape | None = field(default=None, repr=False)  # the shape meshed, for on-demand queries
    face_body: list = field(default_factory=list)  # body (solid) index of each face
    edge_body: list = field(default_factory=list)  # body (solid) index of each edge
    edge_seam: list = field(default_factory=list)  # each edge: a seam (a round face closing on itself), not a corner
    _edge_shapes: list = field(default_factory=list, repr=False)  # build123d edge for each EdgeInfo
    _face_shapes: list = field(default_factory=list, repr=False)  # build123d face for each FaceInfo
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (K,3) the corners (B-rep vertices)
    _vertex_shapes: list = field(default_factory=list, repr=False)  # build123d vertex for each point
    _face_points: dict = field(default_factory=dict, repr=False)

    def face_point(self, f: int) -> np.ndarray:
        """A point well inside face f, on its exact surface: of the middles of its larger mesh
        triangles, the one farthest from the face's edges, moved onto the face. (Near an edge, a
        point could also lie on the neighbouring face, e.g. where a fillet meets it.) Cached."""
        if f not in self._face_points:
            a, b = np.searchsorted(self.tri_face, f, "left"), np.searchsorted(self.tri_face, f, "right")
            tri = self.verts[self.tris[a:b]].astype(float)  # (k, 3, 3)
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            mids = tri[np.argsort(-area)[:24]].mean(1)
            if f < len(self._face_shapes):
                face = self._face_shapes[f]
                border = Compound(face.edges())
                p = max(mids, key=lambda q: _distance(q, border)[0])
                self._face_points[f] = _distance(p, face)[1]
            else:
                self._face_points[f] = mids[0]
        return self._face_points[f]
    _away: dict = field(default_factory=dict, repr=False)
    _ends: dict = field(default_factory=dict, repr=False)  # body -> its edges' ends by vertex (see tangent_chain)
    _edge_index: dict = field(default_factory=dict, repr=False)

    def edge_index(self, edge) -> int | None:
        """The index (into edges) of a build123d edge of the shape, or None."""
        if not self._edge_index:
            for k, e in enumerate(self._edge_shapes):
                self._edge_index.setdefault(hash(e), []).append((k, e))
        return next((k for k, other in self._edge_index.get(hash(edge), []) if other.wrapped.IsSame(edge.wrapped)),
                    None)

    def tangent_chain(self, i: int, cos_tol: float = 0.9994) -> list[int]:
        """Edge i and the edges joined to it end to end without a corner (tangent within 2°), and
        theirs in turn: a filleted outline is picked round in one go. Sorted indices."""
        if not 0 <= i < len(self._edge_shapes):
            return []
        body = self.edge_body[i] if i < len(self.edge_body) else None
        at_vertex: dict = self._ends.get(body, {})  # vertex hash -> [(edge index, vertex, tangent pointing away from it)]
        for k, e in enumerate(self._edge_shapes if body not in self._ends else ()):
            if self.edge_body and k < len(self.edge_body) and self.edge_body[k] != body:
                continue
            vs = e.vertices()
            if not vs:
                continue
            t0, t1 = _vec(e.tangent_at(0.0)), _vec(e.tangent_at(1.0))
            start, end = _vec(e @ 0.0), _vec(e @ 1.0)
            for v in vs:
                p = _vec(v)
                for spot, t in ((start, t0), (end, -t1)):
                    if np.linalg.norm(spot - p) < 1e-6:
                        at_vertex.setdefault(hash(v), []).append((k, v, t / max(np.linalg.norm(t), 1e-12)))
        self._ends[body] = at_vertex
        found, todo = {i}, [i]
        while todo:
            k = todo.pop()
            for v in self._edge_shapes[k].vertices():
                here = [(j, t) for j, other, t in at_vertex.get(hash(v), []) if other.wrapped.IsSame(v.wrapped)]
                mine = [t for j, t in here if j == k]
                for j, t in here:
                    if j not in found and any(float(np.dot(t, m)) < -cos_tol for m in mine):
                        found.add(j)  # leaving the vertex the opposite way to how k arrives: a smooth join
                        todo.append(j)
        return sorted(found)

    def edge_faces(self, i: int) -> list[int]:
        """The faces (indices into faces) edge i bounds."""
        if not 0 <= i < len(self._edge_shapes):
            return []
        e = self._edge_shapes[i]
        return [f for f, face in enumerate(self._face_shapes)
                if any(e.wrapped.IsSame(x.wrapped) for x in face.edges())]

    def edge_loop(self, i: int, face: int | None = None, toward=None) -> list[int]:
        """The edges of the loop edge i is part of, round `face` (one of the faces it bounds; by
        default the one facing most `toward`, a direction to the viewer, else the one with the most
        edges in its loop). Sorted indices."""
        faces = self.edge_faces(i)
        if not faces:
            return [i] if 0 <= i < len(self._edge_shapes) else []
        if face not in faces:
            mid = Vector(*map(float, self.edges[i].mid))
            if toward is not None:
                face = max(faces, key=lambda f: float(np.dot(_vec(self._face_shapes[f].normal_at(mid)), toward)))
            else:
                face = max(faces, key=lambda f: len(self._face_shapes[f].outer_wire().edges()))
        e = self._edge_shapes[i]
        for wire in self._face_shapes[face].wires():
            edges = wire.edges()
            if any(e.wrapped.IsSame(x.wrapped) for x in edges):
                return sorted({k for k in map(self.edge_index, edges) if k is not None})
        return [i]

    def edge_away(self, i: int) -> np.ndarray | None:
        """Unit vector at edge i's middle pointing away from the material: the sum of the
        outward normals of the faces that meet there (convex corner: diagonally out of the
        body; concave: into the empty space). None if it can't be worked out. Cached."""
        if i not in self._away:
            self._away[i] = None
            if self.shape is not None and 0 <= i < len(self._edge_shapes):
                e = self._edge_shapes[i]
                faces = [f for f in self.shape.faces() if any(fe.wrapped.IsSame(e.wrapped) for fe in f.edges())]
                self._away[i] = _edge_out(e, e @ 0.5, [(e, f) for f in faces])
        return self._away[i]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rotate(v, axis, degrees: float) -> np.ndarray:
    """v turned `degrees` right-handed about the unit direction `axis` (Rodrigues)."""
    v, k = np.asarray(v, float), np.asarray(axis, float)
    t = math.radians(degrees)
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * (k @ v) * (1 - math.cos(t))


def face_frame(n) -> tuple[np.ndarray, np.ndarray]:
    """Two directions on a plane with normal n, the same every time for the same plane: u is world X
    laid onto the plane (world Y when the plane faces along X), v = n × u."""
    n = _unit(np.asarray(n, float))
    x = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(x - n * (x @ n))
    return u, np.cross(n, u)


def _vec(v) -> np.ndarray:
    return np.array([v.X, v.Y, v.Z], dtype=float)


_v3 = _vec

TOUCH = 1e-6  # bodies this close (mm) touch, and join when one of them is new


def _touch(a, b) -> bool:
    ba, bb = a.bounding_box(), b.bounding_box()
    if np.any(_vec(ba.max) < _vec(bb.min) - TOUCH) or np.any(_vec(bb.max) < _vec(ba.min) - TOUCH):
        return False
    return a.distance_to(b) <= TOUCH


class JoinError(ValueError):
    """Bodies that overlap but can't be made one."""


def _fused(solids: list) -> list:
    """Solids that touch or overlap made one. The result is checked, as skins that nearly lie on each other
    (the same mesh from two files, a little rounded in each) can come out as scraps or not at all: it is then
    tried again with such skins taken as one."""
    volumes = [abs(s.volume) for s in solids]
    least, most = max(volumes), sum(volumes)
    spare = None
    for tol in (None, 1e-4, 1e-3):
        for clean in (True, False):
            try:
                whole = solids[0].fuse(*solids[1:], tol=tol)
                got = list((whole.clean() if clean else whole).solids())
                v = sum(s.volume for s in got)
                if not got or len(got) > len(solids) or not least * (1 - 1e-4) <= v <= most * (1 + 1e-4):
                    continue
                if all(s.is_valid for s in got):
                    return got
                spare = spare or got
            except Exception:  # (a boolean that gives nothing raises all sorts)
                continue
    if spare is None:
        raise JoinError("the bodies overlap but couldn't be joined: move one, or make it a body of its own")
    return spare


def _join(base: list, new: list):
    """The bodies `base` (kept apart from each other, as they are: say the two halves of a split)
    with the `new` solids added: each new one fuses with what it touches or overlaps, base bodies
    or other new ones; the rest stay separate bodies."""
    items = list(base) + [x for n in new for x in (n.solids() if hasattr(n, "solids") else [n])]
    first_new = len(base)
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j in range(first_new, len(items)):
        for i in range(j):
            if find(i) != find(j) and _touch(items[i], items[j]):
                parent[find(j)] = find(i)
    groups: dict[int, list] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(items[i])
    out = []
    for g in groups.values():
        out += g if len(g) == 1 else _fused(g)
    if not out:
        return None
    return out[0] if len(out) == 1 else Compound(out)


def _volume(shapes) -> float:
    """Volume of a shape, or of a list of shapes (what a boolean gives back), 0 for nothing."""
    if shapes is None:
        return 0.0
    if hasattr(shapes, "volume"):
        return float(shapes.volume)
    return float(sum(_volume(x) for x in shapes))


def _distance(p, shape) -> tuple[float, np.ndarray]:
    """Distance from point p to a shape, and the nearest point on it. (A point inside a solid is at
    distance 0 from it: to measure to its skin, pass Compound(solid.faces()).)"""
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
    d = BRepExtrema_DistShapeShape(v, shape.wrapped)
    d.Perform()
    if not d.IsDone() or d.NbSolution() == 0:
        return math.inf, np.asarray(p, float)
    q = d.PointOnShape2(1)
    return d.Value(), np.array([q.X(), q.Y(), q.Z()])


def _main_solid(shape: Shape) -> Solid:
    solids = shape.solids()
    if not solids:
        raise ValueError("model has no solid")
    return max(solids, key=lambda s: s.volume)


def _edge_out(edge, mid, candidates) -> np.ndarray | None:
    """Direction away from the material at an edge: the sum of the outward normals of the faces
    that meet there (for a convex corner, the diagonal out of the body; for a concave one, into
    the empty space). None if it can't be worked out."""
    normals, seen = [], []
    for fe, face in candidates:
        if not fe.wrapped.IsSame(edge.wrapped) or any(face.wrapped.IsSame(f.wrapped) for f in seen):
            continue
        seen.append(face)
        try:
            normals.append(_vec(face.normal_at(mid)))
        except Exception:
            continue
    if not normals:
        return None
    out = np.sum(normals, axis=0)
    length = float(np.linalg.norm(out))
    return out / length if length > 1e-9 else None


def _body_index(shape: Shape, kind: str):
    """A function giving the solid index (0 if unknown) of a face or edge of `shape`."""
    found = {}
    for k, solid in enumerate(shape.solids()):
        for sub in getattr(solid, kind)():
            found.setdefault(hash(sub), []).append((sub, k))

    def body(sub) -> int:
        return next((k for other, k in found.get(hash(sub), []) if other.wrapped.IsSame(sub.wrapped)), 0)
    return body


def _triangles(face, tol: float) -> tuple[list, list]:
    """A face's corners and triangles; none when it can't be drawn (tessellate itself would raise)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    face.mesh(tol, 0.1)
    if BRep_Tool.Triangulation_s(face.wrapped, TopLoc_Location()) is None:
        return [], []
    return face.tessellate(tol)


_MESHED: list = []  # the last few parts meshed: (shape, tolerance, arrays)


def mesh_arrays(shape: Shape, tol: float = 0.05) -> dict:
    """The display mesh of a shape as plain data (numbers and lists only, so it can be sent between
    processes): mesh_from_arrays turns it back into MeshData for the same shape."""
    for known, t, arrays in _MESHED:
        if known is shape and t == tol:
            return arrays  # (the last step changed nothing, or failed)
    shape_cache.turn()
    verts, tris, owner, faces, face_ids, face_body = [], [], [], [], [], []
    base = 0
    face_of = _body_index(shape, "faces")
    for k, face in enumerate(shape.faces()):
        v, t, info = shape_cache.face_value(face, tol, lambda: _face_drawn(face, tol))
        if not len(t):
            continue  # (nothing to show: a face with no area, or a broken one from a file)
        verts.append(v)
        tris.append(t + base)
        owner.append(np.full(len(t), len(faces), np.int32))
        base += len(v)
        faces.append(info)
        face_ids.append(k)
        face_body.append(face_of(face))
    edges, edge_body = [], []
    edge_of = _body_index(shape, "edges")
    seams = _seams(shape)
    all_edges = shape.edges()
    for e in all_edges:
        _name, mid, pts, _length = shape_cache.edge_facts(e)
        edges.append((mid, pts))
        edge_body.append(edge_of(e))
    out = {"verts": np.concatenate(verts).astype(np.float32) if verts else np.zeros((0, 3), np.float32),
           "tris": np.concatenate(tris).astype(np.uint32) if tris else np.zeros((0, 3), np.uint32),
           "owner": np.concatenate(owner) if owner else np.zeros(0, np.int32), "faces": faces, "face_ids": face_ids,
           "face_body": face_body, "edges": edges, "edge_body": edge_body,
           "edge_seam": [any(e.wrapped.IsSame(s.wrapped) for s in seams.get(hash(e), ())) for e in all_edges],
           **_corners(shape)}
    _MESHED.insert(0, (shape, tol, out))
    del _MESHED[3:]
    return out


def _face_drawn(face, tol: float) -> tuple:
    """(corners, triangles, (centre, normal or None for a face that isn't flat)) of one face."""
    v, t = _triangles(face, tol)
    if not t:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None
    flat = face.geom_type == GeomType.PLANE
    return (np.array([[p.X, p.Y, p.Z] for p in v], float), np.array(t, np.int64),
            (_vec(face.center()), _vec(face.normal_at()) if flat else None))


def _seams(shape: Shape) -> dict:
    """The seam edges (where a round face closes on itself: no corner, nothing to pick), by hash."""
    from OCP.BRep import BRep_Tool
    out: dict = {}
    for f in shape.faces():
        if f.geom_type == GeomType.PLANE:
            continue
        for e in f.edges():
            try:
                if BRep_Tool.IsClosed_s(e.wrapped, f.wrapped):
                    out.setdefault(hash(e), []).append(e)
            except Exception:
                pass
    return out


def _corners(shape: Shape) -> dict:
    """The shape's corners: its vertices, less those only on closed edges (a circle's seam point is
    no corner), as positions and indices into shape.vertices()."""
    closed = [v for e in shape.edges() if e.is_closed for v in e.vertices()]
    ids = [k for k, v in enumerate(shape.vertices()) if not any(v.wrapped.IsSame(c.wrapped) for c in closed)]
    vs = shape.vertices()
    return {"points": np.array([_vec(vs[k]) for k in ids], float).reshape(-1, 3), "point_ids": ids}


def mesh_from_arrays(a: dict, shape: Shape) -> MeshData:
    """MeshData from mesh_arrays(shape) (made here or in another process from the same shape)."""
    all_faces, all_vertices = shape.faces(), shape.vertices()
    return MeshData(a["verts"], a["tris"], a["owner"], [FaceInfo(c, n) for c, n in a["faces"]],
                    [EdgeInfo(m, p) for m, p in a["edges"]], shape, face_body=list(a["face_body"]),
                    edge_body=list(a["edge_body"]), edge_seam=list(a.get("edge_seam", [])),
                    _edge_shapes=list(shape.edges()),
                    _face_shapes=[all_faces[k] for k in a["face_ids"]],
                    points=np.asarray(a.get("points", np.zeros((0, 3))), float).reshape(-1, 3),
                    _vertex_shapes=[all_vertices[k] for k in a.get("point_ids", [])])


def build_mesh(shape: Shape, tol: float = 0.05) -> MeshData:
    return mesh_from_arrays(mesh_arrays(shape, tol), shape)


def atomic_write(path: str, text: str, backup: bool = False) -> None:
    """Replace `path` with `text` in one step: write a temporary file beside it, flush it to disk,
    then rename it over the old one. With backup, the old file is first copied to path.bak."""
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix="." + os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(path):  # keep the file's permissions (mkstemp makes it owner-only)
            os.chmod(tmp, os.stat(path).st_mode & 0o7777)
        else:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)
        if backup and os.path.exists(path):
            shutil.copy2(path, path + ".bak")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:  # make the rename itself survive a power cut
        dfd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _mostly_inside(part: Shape, solid: Shape) -> bool:
    """True when more than half of `solid` overlaps `part`, i.e. the extrusion goes into the body."""
    try:
        res = part.intersect(solid)
        shapes = res if isinstance(res, list) else [res] if res else []
        return sum(s.volume for s in shapes) > 0.5 * solid.volume
    except Exception:  # degenerate boolean: treat as outside
        return False


def _find_edge(part: Shape, mid, tol=1e-3):
    m = np.asarray(mid, float)
    best, best_d = None, tol
    for e in part.edges():
        d = np.linalg.norm(_vec(e @ 0.5) - m)
        if d < best_d:
            best, best_d = e, d
    return best


EXPLODE_ALONG = {"out": "Out from the middle", "x": "Along X", "y": "Along Y", "z": "Along Z"}


def exploded_solids(part, spread: float, along: str = "out") -> list:
    """The bodies of `part` moved apart for an exploded view. Out: each goes `spread` times its distance
    from the middle of them all. Along X, Y or Z: they are put in order along it (by their middles)
    and spaced out from the middle one in steps of `spread` times the tallest body's size that way,
    so a pin in a hole or a stack comes apart even when their middles are close. The order of the
    bodies is kept."""
    solids = part.solids() if part is not None else []
    if spread <= 0 or len(solids) < 2:
        return list(solids)
    centres = np.array([tuple(s.center()) for s in solids], float)
    if along in ("x", "y", "z"):
        a = "xyz".index(along)
        rank = np.empty(len(solids))
        rank[np.argsort(centres[:, a], kind="stable")] = np.arange(len(solids))
        boxes = [s.bounding_box() for s in solids]
        size = max(float((b.max.X, b.max.Y, b.max.Z)[a] - (b.min.X, b.min.Y, b.min.Z)[a]) for b in boxes)
        away = np.zeros_like(centres)
        away[:, a] = (rank - (len(solids) - 1) / 2) * spread * size
    else:
        away = (centres - centres.mean(axis=0)) * spread
    from build123d import Vector
    return [s.translate(Vector(*map(float, d))) if np.any(d) else s for s, d in zip(solids, away)]


def exploded_shape(part, spread: float, along: str = "out"):
    """`exploded_solids` as one shape (the part itself when it isn't exploded)."""
    if part is None or spread <= 0 or len(part.solids()) < 2:
        return part
    from build123d import Compound
    return Compound(exploded_solids(part, spread, along))


SLIVER = 0.05  # mm: a body thinner than this is what a cut that just missed leaves behind


def thickness(solid) -> float:
    """About how thick a body is, were it a plate: its volume over half its skin."""
    area = float(solid.area)
    return 2 * abs(float(solid.volume)) / area if area > 0 else 0.0


def slivers(part) -> list[int]:
    """The bodies too thin to be meant (their numbers)."""
    solids = part.solids() if part is not None else []
    return [k for k, s in enumerate(solids) if len(solids) > 1 and thickness(s) < SLIVER]


def _no_room(kind: str, size: str, value: float, solid, edges, topo) -> str:
    """Why edges can't be rounded or bevelled that much: on a sliver, or beside a face too narrow for it."""
    thick = thickness(solid)
    if thick < SLIVER:
        return (f"the edge is on a sliver only {max(thick, 0.001):.2g} mm thick, left over by an earlier step: "
                f"make that step go right through, then pick the edge again")
    widths = [float(g.area) / float(e.length) for e in edges for g in topo.faces_of(e)
              if g.geom_type == GeomType.PLANE and e.length > 1e-9]
    if widths and min(widths) < value:
        return (f"{kind} {size} is too large: a face beside the edge is only about {max(min(widths), 0.001):.2g} mm wide")
    return f"{kind} {size} is too large for the picked edges or the shape around them"


def _is_seam(topo: refs.Topology, e) -> bool:
    """True when the edge has no corner to round: a seam (the same surface on both sides,
    e.g. down the side of an extruded cylinder) or a smooth join (the faces meet
    tangentially, e.g. where an earlier fillet meets a flat face)."""
    faces = topo.faces_of(e)
    if len(faces) < 2:
        return True
    mid = e @ 0.5
    n0, n1 = (np.asarray(refs._normal_at(f, mid)) for f in faces[:2])
    return abs(float(np.dot(n0, n1))) > 1 - 1e-6


@dataclass
class Document:
    features: list[Feature] = field(default_factory=list)
    part: Shape | None = None
    mesh: MeshData | None = None
    errors: dict[int, str] = field(default_factory=dict)
    units: str = "mm"  # display/input units; geometry is always stored in mm
    variables: dict[str, float] = field(default_factory=dict)  # expression variables
    _shapes: list[Shape | None] = field(default_factory=list, repr=False)  # cached shape after each feature
    rollback: int | None = None  # the rollback marker: only this many steps are applied (None: all)
    shape_source: object = field(default=None, repr=False, compare=False)  # see step_shapes
    _shape_errors: dict = field(default_factory=dict, repr=False)  # why a cached feature failed, by index
    _step_hangs: list = field(default_factory=list, repr=False)  # what hangs on what after each step (joints)
    _hangs: dict = field(default_factory=dict, repr=False)  # the same, while rebuilding
    _outlines: dict = field(default_factory=dict, repr=False)  # step_outline results for the latest mesh
    _dirty_from: int = 0  # index from which to recompute; 0 = full rebuild
    _last_versions: list[int] = field(default_factory=list, repr=False)  # feature version at last rebuild
    looks: list[dict] = field(default_factory=list)  # body colours: {"sig": body signature, "color", "alpha"}
    muted: list[dict] = field(default_factory=list)  # lines not drawn: their edge signatures (see muted_lines)
    _muted_for: tuple = field(default=(None, None), repr=False)  # (part, the muted edges) last worked out
    _looks_for: tuple = field(default=(None, None), repr=False)  # (part, {body: look}) last worked out
    # history folders: {id: {"name", "open"}}; a folder's steps (Feature.folder == id) are always in a row
    folders: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)  # saved views: name -> Camera.state()
    drawings: list = field(default_factory=list)  # 2D drawing sheets: their settings (drawing_dialog.SHEET)
    macros: dict = field(default_factory=dict)  # Python macros kept with the project: {name: code} (see console)
    exploded: float = 0.0  # 💥 Explode's spread, kept with the project (0: the bodies where they are)
    explode_along: str = "out"  # which way they spread (EXPLODE_ALONG)
    variants: dict = field(default_factory=dict)  # variants of the part: name -> {variable: value (mm)}
    variant: str = ""  # the variant the variables are set to now ("" none, or they were changed since)
    # the project's own materials: key ("my:…") -> {"name", "color" [r, g, b], "density" g/cm³, "shine" 0..1,
    # "clear" (see-through)}; a body's look names one like a built-in material (rendering.MATERIALS)
    materials: dict = field(default_factory=dict)

    def follow_variables(self, variables: dict[str, float]) -> list[int]:
        """Take new variable values: every sketch dimension and step size typed with them follows
        (the sketches are solved again). Raises ValueError (and changes nothing) when a sketch can't
        be solved with them or a size can't be worked out. Returns the steps that changed."""
        from .typed_values import evaluate_kept
        solved, sizes = [], []
        for i, f in enumerate(self.features):
            if f.kind == "sketch" and f.sketch is not None:
                sk = Sketch.from_dict(f.sketch.to_dict())
                sk.variables = variables
                if not sk.solve():
                    raise ValueError(f"{f.name or 'a sketch'}: {sk.status}")
                solved.append((i, sk))
            for attr, (text, quantity) in f.exprs.items():
                try:
                    sizes.append((i, attr, evaluate_kept(text, variables, quantity)))
                except ValueError as error:
                    raise ValueError(f"step {i}: {text}: {error}") from None
        before = dict(self.variables)
        self.variables = variables
        changed = set()
        for i, new in solved:
            sk = self.features[i].sketch
            sk.variables = variables
            moved = sk.points != [list(p) for p in new.points] or list(sk.circles) != list(new.circles)
            sk.points = [list(p) for p in new.points]
            sk.circles = list(new.circles)
            for c, t in zip(sk.constraints, new.constraints):
                if c.value != t.value:
                    moved = True
                c.value = t.value  # dimensions that follow the variables
            sk.status, sk.dof = new.status, new.dof
            if moved:
                sk.version += 1
                changed.add(i)
        for i, attr, value in sizes:
            f = self.features[i]
            if abs(getattr(f, attr) - value) > 1e-12:
                setattr(f, attr, value)
                f.version += 1
                changed.add(i)
        for i, f in enumerate(self.features):  # scripts run again with the variables they name
            if f.kind == "script" and f.script and any(
                    before.get(n) != variables.get(n)
                    for n in script_step.names_used(f.script.get("code", ""), {**before, **variables})):
                f.version += 1
                changed.add(i)
        return sorted(changed)

    # -- the project's own materials
    def set_materials(self, materials) -> None:
        """Materials from a project file (anything not understood is left out)."""
        self.materials = {}
        if not isinstance(materials, dict):
            return
        for key, m in materials.items():
            if not (isinstance(key, str) and key.startswith("my:") and isinstance(m, dict)):
                continue
            try:
                colour = [min(max(float(c), 0.0), 1.0) for c in m["color"]][:3] if m.get("color") is not None else None
                density = float(m.get("density", 1.0))
                shine = min(max(float(m.get("shine", 0.3)), 0.0), 1.0)
            except (TypeError, ValueError, KeyError):
                continue
            if (colour is not None and len(colour) != 3) or not 0 < density < 100:
                continue
            self.materials[key] = {"name": str(m.get("name") or "Material"), "color": colour, "density": density,
                                   "shine": shine, "clear": bool(m.get("clear", False))}

    def add_material(self, name: str, color=None, density: float = 1.0, shine: float = 0.3, clear: bool = False) -> str:
        """A new material of the project's own; returns its key."""
        base = "my:" + ("".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-") or "material")
        key, k = base, 2
        while key in self.materials:
            key, k = f"{base}-{k}", k + 1
        self.materials[key] = {"name": name, "color": list(color) if color is not None else None,
                               "density": float(density), "shine": float(shine), "clear": bool(clear)}
        return key

    # -- variants: named sets of variable values (M6 / M8 / M10…), switched between and exported each
    def set_variants(self, variants, current=None) -> None:
        """Variants from a project file (anything not understood is left out)."""
        self.variants = {}
        if isinstance(variants, dict):
            for name, values in variants.items():
                if isinstance(name, str) and name.strip() and isinstance(values, dict):
                    self.variants[name] = {str(k): float(v) for k, v in values.items()
                                           if isinstance(v, (int, float)) and not isinstance(v, bool)}
        self.variant = current if isinstance(current, str) and current in self.variants else ""

    def variant_values(self, name: str) -> dict[str, float]:
        """The variables as variant `name` sets them: its values for the variables there are now (a
        variable it doesn't give keeps its value). KeyError if there is no such variant."""
        given = self.variants[name]
        return {k: float(given.get(k, v)) for k, v in self.variables.items()}

    def use_variant(self, name: str) -> list[int]:
        """Set the variables to variant `name` (see follow_variables, whose ValueError it passes on)."""
        changed = self.follow_variables(self.variant_values(name))
        self.variant = name
        return changed

    def variable_uses(self) -> dict[str, list[tuple[int, int | None]]]:
        """Where each variable acts: {name: [(step, constraint index) for a sketch dimension, or
        (step, None) for a step's size]}, in history order."""
        from .typed_values import names_variable
        uses: dict[str, list] = {n: [] for n in self.variables}
        for i, f in enumerate(self.features):
            if f.kind == "sketch" and f.sketch is not None:
                for cid, c in enumerate(f.sketch.constraints):
                    if c.expression is not None:
                        for n in self.variables:
                            if names_variable(c.expression, {n: 0}):
                                uses[n].append((i, cid))
            for text, _ in f.exprs.values():
                for n in self.variables:
                    if names_variable(text, {n: 0}) and (i, None) not in uses[n]:
                        uses[n].append((i, None))
            if f.kind == "script" and f.script:
                for n in script_step.names_used(f.script.get("code", ""), self.variables):
                    if (i, None) not in uses[n]:
                        uses[n].append((i, None))
        return uses

    def uses(self, i: int) -> list[int]:
        """The steps step i is built from (its profile, sweep path, loft sections, the steps a pattern
        repeats, the construction plane or axis it uses)."""
        g = self.features[i]
        if g.kind == "sketch":
            return [g.datum_ref] if 0 <= g.datum_ref < len(self.features) else []
        refs = [g.sketch_ref, g.path_ref, g.datum_ref] + list(g.section_refs)
        if g.kind == "joint" and g.joint and isinstance(g.joint.get("follows"), int):
            refs.append(g.joint["follows"])  # (the joint it is coupled to)
        return sorted({r for r in refs if 0 <= r < len(self.features)})

    def users(self, i: int) -> list[int]:
        """The steps built from sketch step i."""
        return [j for j in range(len(self.features)) if i in self.uses(j)]

    @property
    def applied(self) -> int:
        """How many steps are applied: those above the rollback marker."""
        n = len(self.features)
        return n if self.rollback is None else max(0, min(self.rollback, n))

    def set_rollback(self, n: int | None) -> None:
        """Put the rollback marker after the first n steps (None or the end: everything applies)."""
        self.rollback = None if n is None or n >= len(self.features) else max(0, n)

    def add(self, f: Feature) -> int:
        """Add a step at the rollback marker (the end, when not rolled back); the marker moves past
        it. Returns its index."""
        pos = self.applied
        self.features.append(f)
        order = list(range(len(self.features) - 1))
        order.insert(pos, len(self.features) - 1)
        self._renumber(order)
        self._settle_folder(pos, f.folder)
        if self.rollback is not None:
            self.set_rollback(pos + 1)
        return pos

    def _renumber(self, order: list[int]) -> None:
        """Put the features in `order` (old indices; any left out are removed) and point every
        reference at its sketch's new place (-1 when that sketch is gone). Cached shapes are kept
        for the steps before the first one that changed place."""
        same = next((k for k, old in enumerate(order) if old != k), len(order))
        same = min(same, len(self.features))
        self._shapes, self._last_versions = self._shapes[:same], self._last_versions[:same]
        self._shape_errors = {j: m for j, m in self._shape_errors.items() if j < same}
        self._dirty_from = min(self._dirty_from, same)
        new = {old: k for k, old in enumerate(order)}
        self.features = [self.features[old] for old in order]
        for g in self.features:
            if g.sketch_ref >= 0:
                g.sketch_ref = new.get(g.sketch_ref, -1)
            if g.path_ref >= 0:
                g.path_ref = new.get(g.path_ref, -1)
            if g.datum_ref >= 0:
                g.datum_ref = new.get(g.datum_ref, -1)
            g.section_refs = [new[r] for r in g.section_refs if r in new]
            if g.kind == "joint" and g.joint and isinstance(g.joint.get("follows"), int):
                g.joint["follows"] = new.get(g.joint["follows"], -1)

    def delete(self, i: int) -> None:
        """Remove a feature; deleting a sketch also removes the steps whose profile or path it is
        (a loft just loses that section)."""
        drop = {i}
        if self.features[i].kind == "sketch":
            drop |= {j for j in self.users(i)
                     if self.features[j].sketch_ref == i or self.features[j].path_ref == i}
        if self.rollback is not None:
            self.rollback -= sum(1 for j in drop if j < self.rollback)
        self._renumber([j for j in range(len(self.features)) if j not in drop])
        self.set_rollback(self.rollback)
        self.tidy_folders()

    def move_check(self, i: int, j: int) -> str | None:
        """Why step i can't be moved to position j (None if it can): a step must stay after the
        sketches it is built from."""
        n = len(self.features)
        if not (0 <= i < n and 0 <= j < n):
            return "there is no such step"
        order = list(range(n))
        order.insert(j, order.pop(i))
        return self.reorder_check(order)

    def reorder_check(self, order: list[int]) -> str | None:
        """Why the steps can't be put in `order` (old indices, each once), None if they can."""
        n = len(self.features)
        if sorted(order) != list(range(n)):
            return "there is no such step"
        at = {old: k for k, old in enumerate(order)}
        for k in range(n):
            for r in self.uses(k):
                if at[r] > at[k]:
                    step, source = self.features[k], self.features[r]
                    what, src = step.name or step.kind, source.name or source.kind
                    return f"{what} (step {k}) is built from {src} (step {r}), so it has to stay after it"
        return None

    def move(self, i: int, j: int) -> None:
        """Move step i to position j, keeping references right. Raises ValueError if it can't go there.
        It joins the folder it lands inside, and leaves its own when it lands outside it."""
        order = list(range(len(self.features)))
        order.insert(j, order.pop(i))
        self.reorder(order, moved={i})

    def reorder(self, order: list[int], moved=()) -> None:
        """Put the steps in `order` (old indices). The `moved` steps (old indices) take the folder of
        where they land; the others keep theirs. Raises ValueError if a step would come before a
        sketch it is built from."""
        why = self.reorder_check(order)
        if why:
            raise ValueError(why)
        moved_now = [order.index(i) for i in moved]
        self._renumber(order)
        for k in sorted(moved_now):
            self._settle_folder(k, self.features[k].folder)
        self.tidy_folders()

    # -- folders: steps grouped under one name in the history; a folder's steps are always in a row
    def _settle_folder(self, k: int, own: str) -> None:
        """Step k has just landed where it is: inside a folder (between two of its steps) it joins
        it; next to steps of its own folder it stays; anywhere else it is in no folder."""
        near = [self.features[m].folder for m in (k - 1, k + 1) if 0 <= m < len(self.features)]
        if len(near) == 2 and near[0] and near[0] == near[1]:
            self.features[k].folder = near[0]
        elif own not in near:
            self.features[k].folder = ""

    def folder_steps(self, fid: str) -> list[int]:
        return [k for k, f in enumerate(self.features) if f.folder == fid]

    def group(self, steps, name: str = "") -> str:
        """Put the steps (which must be next to each other) in a new folder; returns its id. Steps
        already in a folder move to the new one."""
        steps = sorted(set(steps))
        if not steps or any(not 0 <= k < len(self.features) for k in steps):
            raise ValueError("pick the steps to put in a folder")
        if steps != list(range(steps[0], steps[-1] + 1)):
            raise ValueError("the steps of a folder have to be next to each other (drag them together first)")
        n = 1
        while f"f{n}" in self.folders:
            n += 1
        fid = f"f{n}"
        self.folders[fid] = {"name": name or f"Folder {n}", "open": True}
        for k in steps:
            self.features[k].folder = fid
        self.tidy_folders()
        return fid

    def set_folders(self, folders) -> None:
        """The folders from a saved project (anything malformed is dropped)."""
        self.folders = {str(k): {"name": str(v.get("name") or "Folder"), "open": bool(v.get("open", True))}
                        for k, v in (folders or {}).items() if isinstance(v, dict)} if isinstance(folders, dict) else {}
        self.tidy_folders()

    def ungroup(self, fid: str) -> None:
        for f in self.features:
            if f.folder == fid:
                f.folder = ""
        self.folders.pop(fid, None)

    def move_folder(self, fid: str, j: int) -> None:
        """Move a folder's steps together so the first lands at position j (counted among the
        other steps). Raises ValueError if a step would come before a sketch it is built from."""
        inside = self.folder_steps(fid)
        rest = [k for k in range(len(self.features)) if k not in inside]
        j = max(0, min(j, len(rest)))
        self.reorder(rest[:j] + inside + rest[j:])

    def tidy_folders(self) -> None:
        """Keep folders whole: one that was split gets a folder of its own for each later part (with
        the same name), steps naming a folder that doesn't exist leave it, and empty folders go."""
        seen, last = set(), None
        for k, f in enumerate(self.features):
            if f.folder and f.folder not in self.folders:
                f.folder = ""
            if f.folder and f.folder in seen and f.folder != last:  # a second run of it
                old, n = f.folder, 1
                while f"f{n}" in self.folders:
                    n += 1
                self.folders[f"f{n}"] = dict(self.folders[old])
                m = k
                while m < len(self.features) and self.features[m].folder == old:
                    self.features[m].folder = f"f{n}"
                    m += 1
            if f.folder:
                seen.add(f.folder)
            last = f.folder
        used = {f.folder for f in self.features}
        self.folders = {k: v for k, v in self.folders.items() if k in used}

    def invalidate_from(self, i: int) -> None:
        """Mark the cache invalid from feature i onward (their inputs changed)."""
        self._dirty_from = max(0, i)

    @staticmethod
    def _feature_version(f: Feature) -> int:
        """Combined version of a feature and its sketch (if present)."""
        v = f.version
        if f.sketch is not None and f.sketch.version > v:
            v = f.sketch.version
        return v

    def part_before(self, i: int):
        """The part as it is before step i (None: there is none yet)."""
        return next((s for s in (self.step_shapes(k)[1] for k in range(i - 1, -1, -1)) if s is not None), None)

    def drag_operation(self, sketch_ref: int, dist: float, profiles) -> str:
        """What dragging sketch regions `dist` along the sketch's normal should do to the model as it
        is: "add", "cut" or "new" (a body of its own). Regions on a flat face of the model add when
        dragged out of it and cut when dragged into it; on a plane of their own, dragging up (along
        the normal) makes a new body and dragging down cuts what it goes into (else a new body too).
        With no model yet it simply adds."""
        part = self.part
        if part is None or not part.solids():
            return "add"
        sk = self.features[sketch_ref].sketch
        n = np.asarray(sk.plane.normal, float)
        spots = [Vector(*sk.plane.to3d(*p)) for p in (profiles or sk.selection or [])]
        if not spots:
            spots = [Vector(*sk.plane.to3d(*r.sample)) for r in sk.regions()[:1]]
        for face in part.faces():
            if face.geom_type != GeomType.PLANE:
                continue
            out = _vec(face.normal_at())
            if abs(float(out @ n)) < 1 - 1e-6:
                continue
            if any(face.distance_to(q) < 1e-5 for q in spots):
                return "add" if dist * float(out @ n) > 0 else "cut"
        if dist > 0:
            return "new"
        solid = sk.solid(dist, profiles)
        try:
            res = part.intersect(solid) if solid is not None else None
            shapes = res if isinstance(res, list) else [res] if res else []
            return "cut" if sum(x.volume for x in shapes) > 1e-6 else "new"
        except Exception:
            return "new"

    def cut_flips(self, sketch_ref: int, dist: float, profiles) -> bool:
        """Whether cutting with sketch regions `dist` deep should go the other way from the sketch's plane:
        when there is more of the model on that side (a sketch on a face is drawn from outside)."""
        sk = self.features[sketch_ref].sketch
        if self.part is None:
            return False

        def meets(d: float) -> float:
            try:
                solid = sk.solid(d, profiles)
                return 0.0 if solid is None else _volume(self.part.intersect(solid))
            except Exception:  # (a boolean that fails says nothing about the side)
                return 0.0
        for d in (abs(dist), float(self.part.bounding_box().diagonal) * 2):  # (as deep as asked; else at all)
            out, back = meets(d), meets(-d)
            if max(out, back) > 1e-6:
                return back > out * (1 + 1e-6)
        return False

    def rebuild(self, dirty_from: int | None = None) -> None:
        """Replay the history. A feature that fails is reported in `errors` and skipped: the model
        carries on from the last good shape, so later features that don't need it still apply.

        `dirty_from` (default: auto-detected from feature/sketch versions, or the cached `_dirty_from`)
        is the first index to recompute; features before it reuse their cached shapes.
        Pass 0 for a full rebuild.
        """
        if dirty_from is None and self._shapes:
            # find the first feature whose version (or its sketch's version) changed since the last rebuild
            dirty_from = next((i for i, f in enumerate(self.features)
                               if i >= len(self._last_versions) or self._last_versions[i] != self._feature_version(f)),
                               self._dirty_from)
        if dirty_from is not None:
            self._dirty_from = dirty_from
        start = self._dirty_from
        part, self.errors = None, {}
        self._hangs = {}  # what hangs on what (joints), as it is after the step before (see _hang_state)
        for i, f in enumerate(self.features[:self.applied]):  # the steps after the marker are rolled back
            if i < start and i < len(self._shapes) and (self._shapes[i] is not None or i in self._shape_errors):
                part = self._shapes[i]
                self._hangs = self._step_hangs[i] if i < len(self._step_hangs) else {}
                if i in self._shape_errors:  # it failed then, and nothing before it has changed since
                    self.errors[i] = self._shape_errors[i]
                continue
            self._shape_errors = {j: m for j, m in self._shape_errors.items() if j < i}
            before = part
            try:
                part = self._apply(part, f)
            except Exception as e:  # kernel errors are reported per feature, which is then skipped
                self.errors[i] = self._shape_errors[i] = str(e) or type(e).__name__
            if part is not before and self._hangs and not (f.kind == "joint" and i not in self.errors):
                self._hangs = self._follow_hangs(part)
            # cache this shape (even for sketches, hidden and failed features, part is unchanged)
            self._shapes = self._shapes[:i] + [part]
            self._step_hangs = self._step_hangs[:i] + [self._hangs]
        self._last_versions = [self._feature_version(f) for f in self.features[:self.applied]]
        self.part = part
        self.mesh = build_mesh(part) if part is not None else None

    def step_outline(self, i: int) -> tuple[set[int], set[int]]:
        """The faces and edges of the current model that step i made, as mesh indices: faces lying on
        the shape that step produced but not on the shape before it (and their edges). For a sketch,
        what the steps using it made. Empty for hidden and failed steps, or when it left nothing."""
        m = self.mesh
        if m is None or not (0 <= i < self.applied):
            return set(), set()
        f = self.features[i]
        if f.kind == "sketch":
            faces, edges = set(), set()
            for j in self.users(i):
                fj, ej = self.step_outline(j)
                faces |= fj
                edges |= ej
            return faces, edges
        key = (id(m), i, self._feature_version(f))
        cache = self._outlines
        if key not in cache:
            before, after = self.step_shapes(i)
            faces = set()
            if after is not None and i not in self.errors:
                after_skin = Compound(after.faces())
                before_skin = Compound(before.faces()) if before is not None else None
                for k in range(len(m.faces)):
                    p = m.face_point(k)
                    if _distance(p, after_skin)[0] < 1e-4 and (
                            before_skin is None or _distance(p, before_skin)[0] > 1e-4):
                        faces.add(k)
            mine = [m._face_shapes[k] for k in faces]
            edges = {j for j, e in enumerate(m._edge_shapes)
                     if any(fe.wrapped.IsSame(e.wrapped) for face in mine for fe in face.edges())}
            cache.clear()  # only the latest model's outlines are kept
            cache[key] = (faces, edges)
        return cache[key]

    def step_shapes(self, i: int) -> tuple:
        """(shape before step i, shape after it); after is None when step i changed nothing (a sketch,
        a hidden or failed step) or isn't built. Rebuilds made elsewhere (the app's worker process)
        set `shape_source` to fetch them instead."""
        if self.shape_source is not None:
            return self.shape_source(i)
        if i >= len(self._shapes):
            return None, None
        after, before = self._shapes[i], self._shapes[i - 1] if i > 0 else None
        return before, (None if after is before else after)

    # -- body colours
    def body_looks(self) -> dict[int, dict]:
        """{body index: {"color": [r, g, b] or None, "alpha"[, "hidden": True]}} for the bodies of the current part that
        have a look. Each look follows its body as the history changes it: by its signature, or else
        the one body of the same volume (a body that was moved). A look whose body is gone is kept,
        in case the body comes back (a step switched back on)."""
        part = self.part
        if self._looks_for[0] is part and part is not None:
            return self._looks_for[1]
        out: dict[int, dict] = {}
        solids = part.solids() if part is not None else []
        if solids:
            scale = max(float(part.bounding_box().diagonal), 1e-6)
            for look in self.looks:
                b = self._find_body(solids, look["sig"], scale)
                if b is None:
                    continue
                look["sig"] = refs.body_signature(solids[b])  # follow it
                out[b] = {"color": look.get("color"), "alpha": float(look.get("alpha", 1.0)),
                          **({"hidden": True} if look.get("hidden") else {}),
                          **({"material": look["material"]} if look.get("material") else {}),
                          **({"name": look["name"]} if look.get("name") else {}),
                          **({"density": float(look["density"])} if look.get("density") else {})}
        self._looks_for = (part, out)
        return out

    @staticmethod
    def _find_body(solids, sig, scale) -> int | None:
        try:
            return refs.resolve_body(solids, sig, scale)
        except refs.RefError:
            same = [i for i, s in enumerate(solids) if abs(float(s.volume) - sig["volume"]) <= 1e-6 * max(sig["volume"], 1)]
            return same[0] if len(same) == 1 else None

    def set_look(self, body: int, **change) -> None:
        """Change body's look (color=[r, g, b] or None for the default, alpha=1 opaque .. 0.1,
        hidden: not shown, material: a rendering.MATERIALS key or None, name: what it is called or
        None, density: g/cm³ instead of its material's, or None); a look back to the default is dropped."""
        solids = self.part.solids()
        current = self.body_looks()
        scale = max(float(self.part.bounding_box().diagonal), 1e-6)
        self.looks = [lk for lk in self.looks if self._find_body(solids, lk["sig"], scale) != body]
        look = {"color": None, "alpha": 1.0, "hidden": False, "material": None, "name": None, "density": None}
        look.update(current.get(body, {}))
        look.update(change)
        if (look["color"] is not None or look["alpha"] < 1.0 or look["hidden"] or look["material"] or look["name"]
                or look["density"]):
            self.looks.append({"sig": refs.body_signature(solids[body]), "color": look["color"],
                               "alpha": float(look["alpha"]), **({"hidden": True} if look["hidden"] else {}),
                               **({"material": look["material"]} if look["material"] else {}),
                               **({"name": look["name"]} if look["name"] else {}),
                               **({"density": float(look["density"])} if look["density"] else {})})
        self._looks_for = (None, None)

    def muted_edges(self) -> set[int]:
        """The edges of the current part picked to be muted (indices, as in mesh.edges)."""
        if self._muted_for[0] is not self.part or self._muted_for[1] is None:
            self._muted_for = (self.part, set().union(*muted_lines.find(self.part, self.muted)))
        return self._muted_for[1]

    def set_muted(self, sigs) -> None:
        """The muted lines as a file (or undo) has them."""
        self.muted = [copy.deepcopy(s) for s in sigs if isinstance(s, dict) and {"mid", "length"} <= set(s)] \
            if isinstance(sigs, list) else []
        self._muted_for = (None, None)

    def mute_edges(self, edges, on: bool = True) -> None:
        """Don't draw these edges, or draw them again."""
        self.muted = muted_lines.change(self.part, self.muted, set(edges), on)
        self._muted_for = (None, None)

    def step_inputs(self, i: int) -> dict:
        """What step i was picked on, found on the shape before it: {"lines": polylines (world points
        of the picked faces' edges, the picked edges, the picked bodies' edges), "points": picked
        corners}. Whatever can't be found (the step is rolled back, or the model changed under it)
        is left out. A fillet's edges are gone from the finished model, so they come from here."""
        out = {"lines": [], "points": []}
        if not 0 <= i < self.applied:
            return out
        f = self.features[i]
        if f.kind == "sketch" or not f.ref_sigs:
            return out
        key = ("in", id(self.mesh), i, self._feature_version(f))
        if key in self._outlines:
            return self._outlines[key]
        before, _ = self.step_shapes(i)
        if before is not None:
            topo = refs.topology(before)
            for sig in f.ref_sigs:
                try:
                    kind = sig.get("kind")
                    if kind == "face":
                        out["lines"] += [refs.edge_path(e) for e in refs.resolve_any_face(topo, sig).edges()
                                         if len(topo.faces_of(e)) > 1]  # not a seam
                    elif kind == "edge":
                        out["lines"].append(refs.edge_path(refs.resolve_edge(topo, sig)))
                    elif kind == "vertex":
                        out["points"].append(tuple(map(float, _vec(refs.resolve_vertex(topo, sig)))))
                    elif kind == "body":
                        solids = before.solids()
                        scale = max(float(before.bounding_box().diagonal), 1e-6)
                        body = solids[refs.resolve_body(solids, sig, scale)]
                        out["lines"] += [refs.edge_path(e) for e in body.edges() if len(topo.faces_of(e)) > 1]
                except Exception:  # not found: nothing to show for it
                    continue
        for k in [k for k in self._outlines if k[0] == "in" and k[1] != id(self.mesh)]:
            del self._outlines[k]  # only the latest model's are kept
        self._outlines[key] = out
        return out

    def _switched_off_input(self, f: Feature) -> None:
        """Raise if step f is built from a step that is switched off (a sketch being hidden only
        hides its curves, so it doesn't count)."""
        me = next((k for k, g in enumerate(self.features) if g is f), None)
        if me is None:
            return
        for r in self.uses(me):
            g = self.features[r]
            if g.kind != "sketch" and not g.visible:
                raise ValueError(f"it is built from step {r} ({g.name or g.kind}), which is switched off")
            if g.kind == "sketch" and r in self.errors:  # its curves aren't where they should be
                raise ValueError(f"its sketch, step {r} ({g.name}), failed")

    def tool_shape(self, part: Shape | None, f: Feature) -> Shape:
        """The shape an extrude, revolve, sweep, loft or hole adds to the part or takes from it."""
        if f.kind in ("extrude", "revolve"):
            if not 0 <= f.sketch_ref < len(self.features) or self.features[f.sketch_ref].kind != "sketch":
                raise ValueError(f"{f.kind} has no valid sketch")
            sketch = self.features[f.sketch_ref].sketch
            sketch.variables = self.variables
            if f.kind == "extrude":
                dist = -f.value if f.flip else f.value
                if f.through and f.cut and not f.auto and not f.new_body:
                    dist = self._reach(part, sketch.plane, -1 if (f.value < 0) != f.flip else 1)
                solid = sketch.solid(dist, f.profiles, f.taper)
                if solid is None:
                    raise ValueError("sketch has no matching closed region or distance is zero")
                return solid
            if f.axis not in ("u", "v"):
                raise ValueError("revolve axis must be sketch U or V")
            most = 360 * (MAX_TURNS if f.pitch else 1)
            if abs(f.value) < 1e-6 or abs(f.value) > most:
                raise ValueError(f"revolve angle must be between 0 and {most} degrees")
            if f.datum_ref >= 0:
                at = self._datum_at(f.datum_ref, "axis", "its axis")
                n, o = np.asarray(sketch.plane.normal, float), np.asarray(sketch.plane.origin, float)
                if abs(float(n @ np.asarray(at["dir"]))) > 1e-6 or abs(float(n @ (np.asarray(at["point"]) - o))) > 1e-4:
                    raise ValueError("its axis must lie in the sketch's plane")
                axis = Axis(tuple(at["point"]), tuple(at["dir"]))
            else:
                direction = sketch.plane.xdir if f.axis == "u" else sketch.plane.ydir
                axis = Axis(sketch.plane.origin, direction)
            faces = sketch.profile_faces(f.profiles)
            if not faces:
                raise ValueError("sketch has no matching closed region")
            solid = None
            for face in faces:
                face = sketch.plane.b123d().from_local_coords(face)
                revolved = _helical(face, axis, f.value, f.pitch) if f.pitch else Solid.revolve(face, f.value, axis)
                solid = revolved if solid is None else solid.fuse(revolved).clean()
            return solid
        if f.kind == "sweep":
            profile_sketch = self._sketch_for_feature(f.sketch_ref, "sweep profile")
            path_sketch = self._sketch_for_feature(f.path_ref, "sweep path")
            profile_faces = profile_sketch.profile_faces(f.profiles)
            if len(profile_faces) != 1:
                raise ValueError("sweep requires exactly one closed profile region")
            paths = [Edge.make_line(path_sketch.plane.to3d(*path_sketch.points[a]),
                                    path_sketch.plane.to3d(*path_sketch.points[b]))
                     for a, b in path_sketch.lines]
            wires = Wire.combine(paths)
            if len(wires) != 1 or not wires[0].is_valid:
                raise ValueError("sweep path must be one connected set of sketch lines")
            face = profile_sketch.plane.b123d().from_local_coords(profile_faces[0])
            return Solid.sweep(face, wires[0])
        if f.kind == "loft":
            if len(f.section_refs) < 2:
                raise ValueError("loft requires at least two section sketches")
            section_faces = []
            for ref in f.section_refs:
                section_sketch = self._sketch_for_feature(ref, "loft section")
                faces = section_sketch.profile_faces()
                if len(faces) != 1:
                    raise ValueError("each loft section must contain exactly one closed profile")
                section_faces.append(section_sketch.plane.b123d().from_local_coords(faces[0]))
            try:
                solid = loft(section_faces)
                ok = solid is not None and solid.is_valid and abs(solid.volume) > 1e-9
            except Exception:
                ok = False
            if not ok:
                raise ValueError("can't loft through those sections (are two of them on the same plane?)")
            return solid
        return self._hole_cutter(part, f)

    def _apply(self, part: Shape | None, f: Feature) -> Shape | None:
        if f.visible:
            self._switched_off_input(f)
        if f.kind == "sketch" and f.datum_ref >= 0:  # on a construction plane: it goes where the plane is
            o, x, n = construction.plane_frame(self._datum_at(f.datum_ref, "plane", "the plane it is on"))
            f.sketch.plane = SketchPlane(*(tuple(map(float, v)) for v in (o, x, n)))
        elif f.kind == "sketch" and f.ref_sigs:  # on a face: the same
            f.sketch.plane, sig = sketch_face.follow(f.sketch.plane, f.ref_sigs[0], part)
            f.ref_sigs = [sig]
        if f.kind == "sketch" and f.sketch.projected:  # model edges in it: where they are now
            f.sketch.variables = self.variables
            projection.update(f.sketch, part)
        if f.kind == "sketch" or not f.visible:
            return part
        if f.kind in ("plane", "axis"):
            base = None
            if f.kind == "plane" and f.datum["base"] == "step":
                base = self._datum_at(f.datum_ref, "plane", "the plane it is placed from")
            f.ref_sigs = construction.build(part, f.datum, f.ref_sigs, base) or f.ref_sigs
            return part
        if f.kind in ("extrude", "revolve", "sweep", "loft"):
            solid = self.tool_shape(part, f)
            if f.new_body:
                return self._apart(part, solid)
            only, cut = self._kept_to(part, f), f.cut
            if f.kind == "extrude" and f.auto:
                near = part if only is None else self._bodies([part.solids()[k] for k in only])
                cut = f.resolved_cut = part is not None and _mostly_inside(near, solid)
            return self._combine(part, solid, cut, only)
        if f.kind == "pushpull":
            if part is None:
                raise ValueError("nothing to push/pull")
            topo = refs.topology(part)
            sig = f.ref_sigs[0] if f.ref_sigs else {"kind": "face", "center": list(f.face[0]),
                                                     "normal": list(f.face[1])}
            face = refs.resolve_face(topo, sig, "its face")
            # follow the face: store where it is now
            f.ref_sigs = [refs.face_signature(topo, face)]
            f.face = (tuple(map(float, _vec(face.center()))), tuple(map(float, f.face[1])))
            n = np.asarray(f.face[1], float) * f.value
            solid = Solid.extrude(face, Vector(float(n[0]), float(n[1]), float(n[2])))
            return self._combine(part, solid, f.value < 0)
        if f.kind == "hole":
            return self._hole(part, f)
        if f.kind in ("shell", "thicken"):
            return self._shell(part, f)
        if f.kind == "offset_face":
            return self._offset_faces(part, f)
        if f.kind == "tilt_face":
            return self._tilt_face(part, f)
        if f.kind == "flush_face":
            return self._flush_face(part, f)
        if f.kind == "slide_face":
            return self._slide_face(part, f)
        if f.kind == "curve_face":
            return self._curve_face(part, f)
        if f.kind == "thread":
            return self._thread(part, f)
        if f.kind == "rib":
            return self._rib(part, f)
        if f.kind == "lettering":
            return self._lettering(part, f)
        if f.kind == "delete_face":
            return self._delete_faces(part, f)
        if f.kind == "pattern":
            return self._pattern(part, f)
        if f.kind == "component":
            return self._component(part, f)
        if f.kind == "joint":
            return self._joint(part, f)
        if f.kind == "sheet":
            solid = self.sheet_solid(f)
            return self._apart(part, solid) if f.new_body else self._combine(part, solid, False)
        if f.kind == "script":
            return self._script(part, f)
        if f.kind == "import":
            if not f.imported or not f.imported.get("brep"):
                raise ValueError("the imported part is missing from the project")
            shape = imports.shape_of(f.imported)
            try:
                return self._combine(part, shape, False)
            except JoinError:  # (better beside the others than not there)
                return self._bodies(list(part.solids()) + list(shape.solids()))
        if f.kind in ("fillet", "chamfer"):
            if part is None:
                raise ValueError("nothing to modify")
            if not f.edges:
                raise ValueError("no edges picked")
            size = "radius" if f.kind == "fillet" else "length"
            if not f.value > 0:
                raise ValueError(f"{f.kind} {size} must be greater than zero")
            topo = refs.topology(part)
            edges = []
            for k, m in enumerate(f.edges):
                sig = f.ref_sigs[k] if k < len(f.ref_sigs) else {"kind": "edge", "mid": list(m)}
                what = "its edge" if len(f.edges) == 1 else f"edge {k + 1} of {len(f.edges)}"
                e = refs.resolve_edge(topo, sig, what)
                if any(e.wrapped.IsSame(x.wrapped) for x in edges):
                    raise refs.RefError(f"{what} now matches the same edge as another picked edge")
                edges.append(e)
            # follow the edges: store where they are now
            f.ref_sigs = [refs.edge_signature(topo, e) for e in edges]
            f.edges = [tuple(sig["mid"]) for sig in f.ref_sigs]
            f.edge_refs = [refs.edge_path(e) for e in edges]
            if f.kind == "fillet":
                f.edge_dirs = [None if sig["dir"] is None else tuple(sig["dir"]) for sig in f.ref_sigs]
            corners = [e for e in edges if not _is_seam(topo, e)]
            if not corners:
                raise ValueError("picked edge is a seam or a smooth join (no corner) — cannot be rounded")
            solids = part.solids()
            modified: list[Solid] = []
            for s in solids:
                s_edges = [e for e in corners if e in s.edges()]
                if not s_edges:
                    modified.append(s)
                    continue
                try:
                    modified.append(s.fillet(f.value, s_edges) if f.kind == "fillet"
                                    else s.chamfer(f.value, None, s_edges))
                except Exception as e:  # build123d's own message names its API (max_fillet())
                    raise ValueError(_no_room(f.kind, size, f.value, s, s_edges, topo)) from e
            # Multi-solid parts (e.g. a disconnected model) keep every modified
            # body; fuse into one Part rather than the old Solid(...) container.
            return modified[0] if len(modified) == 1 else Compound(modified)  # bodies stay apart
        if f.kind in ("move", "mirror"):
            return self._move_bodies(part, f)
        if f.kind == "split":
            return self._split(part, f)
        if f.kind == "combine":
            return self._combine_bodies(part, f)
        raise ValueError(f"unknown feature {f.kind}")

    AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    PLANE_NORMALS = {"YZ": "x", "XZ": "y", "XY": "z"}

    def _move_bodies(self, part: Shape | None, f: Feature) -> Shape:
        """Move/rotate or mirror the picked bodies; with `copy` the originals stay too.
        Bodies that end up touching or overlapping join into one."""
        if part is None:
            raise ValueError(f"nothing to {f.kind}")
        if not f.ref_sigs:
            raise ValueError("no body picked")
        if f.kind == "move" and f.rot_axis not in self.AXES and f.rot_axis != "ref":
            raise ValueError("rotation axis must be X, Y or Z, or an axis step")
        turn_about = mirror_at = None
        if f.kind == "move" and f.rot_axis == "ref":
            turn_about = self._datum_at(f.datum_ref, "axis", "its axis")
        if f.kind == "mirror":
            mirror_at = self._cut_plane(part, f)
        solids = part.solids()
        picked = self._picked_bodies(part, f)
        rest = [s for j, s in enumerate(solids) if j not in picked]
        out = []
        for i in picked:
            s = solids[i]
            if f.kind == "move":
                t = s
                if abs(f.angle) > 1e-12:
                    axis = (Axis(tuple(turn_about["point"]), tuple(turn_about["dir"])) if turn_about is not None
                            else Axis(s.center(), self.AXES[f.rot_axis]))
                    t = t.rotate(axis, f.angle)
                t = t.translate(Vector(*map(float, f.offset)))
            else:
                t = s.mirror(Plane(origin=mirror_at[0], z_dir=mirror_at[1]))
            if f.copy:
                out.append(s)
            out.append(t)
        return _join(rest, out)

    def _kept_to(self, part, f: Feature) -> list[int] | None:
        """The only bodies f joins or cuts, or None: whichever it meets."""
        return self._picked_bodies(part, f) if part is not None and f.body_sigs() else None

    @staticmethod
    def _reach(part, plane: SketchPlane, way: int) -> float:
        """How far a cut from the plane goes (along its normal, or back for way < 0) to come out of the part."""
        if part is None:
            raise ValueError("cut needs an existing body")
        bb = part.bounding_box()
        n, o = np.asarray(plane.normal, float) * way, np.asarray(plane.origin, float)
        far = max(float(n @ (np.array([x, y, z]) - o)) for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y)
                  for z in (bb.min.Z, bb.max.Z))
        if far < 1e-6:
            raise ValueError("nothing to cut on that side: Flip it")
        return way * (far + 1.0)  # (clear of the last face)

    def _picked_bodies(self, part, f: Feature) -> list[int]:
        """The solids of `part` that f's body signatures refer to; the signatures follow them."""
        solids = part.solids()
        scale = max(float(part.bounding_box().diagonal), 1e-6)
        sigs = [g for g in f.ref_sigs if g.get("kind", "body") == "body"]
        if not sigs:
            raise ValueError("no body picked")
        picked: list[int] = []
        for k, sig in enumerate(sigs):
            what = "its body" if len(sigs) == 1 else f"body {k + 1} of {len(sigs)}"
            i = refs.resolve_body(solids, sig, scale, what)
            if i in picked:
                raise refs.RefError(f"{what} now matches the same body as another picked body")
            picked.append(i)
        others = [g for g in f.ref_sigs if g.get("kind", "body") != "body"]
        f.ref_sigs = [refs.body_signature(solids[i]) for i in picked] + others  # follow the bodies
        return picked

    def _cut_plane(self, part, f: Feature) -> tuple:
        """(origin, normal) of a mirror's or split's plane: a world plane at `value`, a plane step, or
        a picked flat face (found again on `part`; its signature in ref_sigs follows it)."""
        if f.plane == "ref":
            at = self._datum_at(f.datum_ref, "plane", "its plane")
            return tuple(at["origin"]), tuple(at["normal"])
        if f.plane == "face":
            k = next((k for k, g in enumerate(f.ref_sigs) if g.get("kind") == "face"), None)
            if k is None:
                raise ValueError("its face is missing")
            topo = refs.topology(part)
            face = refs.resolve_face(topo, f.ref_sigs[k], "its face")
            if face.geom_type != GeomType.PLANE:
                raise ValueError("its face is no longer flat")
            f.ref_sigs[k] = refs.face_signature(topo, face)
            return tuple(_v3(face.center())), tuple(_v3(face.normal_at()))
        if f.plane not in self.PLANE_NORMALS:
            raise ValueError(f"{f.kind} plane must be YZ, XZ or XY, a plane step or a face")
        n = np.asarray(self.AXES[self.PLANE_NORMALS[f.plane]])
        return tuple(n * f.value), tuple(n)

    def _split(self, part, f: Feature) -> Shape:
        """Cut the picked bodies in two along a plane; keep both pieces (as separate bodies) or the
        one above or below it (along the plane's normal)."""
        if part is None:
            raise ValueError("nothing to split")
        if f.keep not in ("both", "above", "below"):
            raise ValueError("keep must be both, above or below")
        origin, normal = self._cut_plane(part, f)
        o, n = np.asarray(origin, float), np.asarray(normal, float)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        solids = part.solids()
        picked = self._picked_bodies(part, f)
        out = [s for j, s in enumerate(solids) if j not in picked]
        for k, i in enumerate(picked):
            what = "the body" if len(picked) == 1 else f"body {k + 1}"
            pieces = []
            for piece in solids[i].split(Plane(origin=tuple(o), z_dir=tuple(n)), keep=Keep.BOTH):
                if piece is not None:
                    pieces += piece.solids()
            above = [q for q in pieces if float((_v3(q.center()) - o) @ n) > 0]
            below = [q for q in pieces if float((_v3(q.center()) - o) @ n) <= 0]
            if not above or not below:
                raise ValueError(f"the plane doesn't cut {what}")
            out += {"both": above + below, "above": above, "below": below}[f.keep]
        return out[0] if len(out) == 1 else Compound(out)

    OPS = ("union", "subtract", "intersect")

    def _combine_bodies(self, part, f: Feature) -> Shape:
        """Union, subtract or intersect the picked bodies. Subtract takes the others from the first
        picked body; with `copy` the tools (subtract) or all the originals (intersect) stay too. The other bodies
        are left as they are, apart from the result."""
        if part is None:
            raise ValueError("nothing to combine")
        if f.op not in self.OPS:
            raise ValueError("the operation must be union, subtract or intersect")
        solids = part.solids()
        picked = self._picked_bodies(part, f)
        if len(picked) < 2:
            raise ValueError("pick two or more bodies")
        out = [s for j, s in enumerate(solids) if j not in picked]
        first, tools = solids[picked[0]], [solids[i] for i in picked[1:]]
        if f.op == "union":
            result = first.fuse(*tools).clean().solids()
            if len(result) == len(picked):
                raise ValueError("the bodies don't touch")
            return self._bodies(out + list(result))
        if f.op == "subtract":
            result = first.cut(*tools).clean()
            if abs(_volume([result]) - first.volume) < 1e-9 * max(first.volume, 1.0):
                raise ValueError("the other bodies don't overlap the first one")
            pieces = list(result.solids())
        else:
            pieces = [first]
            for t in tools:  # what every body shares
                got = []
                for p in pieces:
                    r = p.intersect(t)
                    for x in ([] if r is None else r if isinstance(r, list) else [r]):
                        got += [q.clean() for q in x.solids() if q.volume > 1e-9]
                if not got:
                    raise ValueError("the bodies don't all overlap")
                pieces = got
        if not pieces:
            raise ValueError("nothing is left")
        kept = ([first] if f.op == "intersect" else []) + tools if f.copy else []
        return self._bodies(out + pieces + kept)

    def _script(self, part, f: Feature):
        """The shape a script step's Python makes, as a body of its own, joined or cut."""
        code = (f.script or {}).get("code", "")
        if not code.strip():
            raise ValueError("the script is empty")
        if not script_step.is_trusted(code):
            raise ValueError("not run: a script that came with the project — double-click it to read it, "
                             "then OK runs it if you trust it")
        shape = script_step.run(code, self.variables, part)
        op = f.script.get("op", "new")
        if op == "cut":
            return self._combine(part, shape, True)
        if op == "add":
            return shape if part is None else _join(part.solids(), list(shape.solids()))
        return self._apart(part, shape)

    @classmethod
    def _apart(cls, part, solid):
        """`solid` added as a body (or bodies) of its own, not joined to what it touches."""
        return cls._bodies((part.solids() if part is not None else []) + list(solid.solids()))

    @staticmethod
    def _bodies(solids: list):
        return solids[0] if len(solids) == 1 else Compound(solids)

    def _datum_at(self, i: int, kind: str, what: str) -> dict:
        """Where construction step i (a plane or an axis) is; raises if it is gone or failed."""
        if not 0 <= i < len(self.features) or self.features[i].kind != kind:
            raise ValueError(f"{what} is gone")
        d = self.features[i].datum
        if i in self.errors or d is None or d.get("at") is None:
            raise ValueError(f"{what} (step {i}) failed")
        return d["at"]

    def _sketch_for_feature(self, index: int, role: str) -> Sketch:
        if not 0 <= index < len(self.features) or self.features[index].kind != "sketch":
            raise ValueError(f"{role} has no valid sketch")
        sketch = self.features[index].sketch
        sketch.variables = self.variables
        return sketch

    def _pattern(self, part, f: Feature):
        """Repeat what the source steps did to the part (material added, material taken away) at
        each place of the pattern. The steps' shapes before and after come from the rebuild."""
        if part is None:
            raise ValueError("nothing to pattern")
        if not f.section_refs:
            raise ValueError("the step it repeats is gone")
        me = next(k for k, g in enumerate(self.features) if g is f)
        added, removed = [], []  # (what it did, the bodies it was limited to: their signatures, or none)
        for s in f.section_refs:
            if not 0 <= s < me or s >= len(self._shapes):
                raise ValueError(f"step {s} must come before the pattern")
            if s in self.errors:
                raise ValueError(f"step {s}, which it repeats, failed")
            before, after = (self._shapes[s - 1] if s > 0 else None), self._shapes[s]
            if after is before or after is None:
                raise ValueError(f"step {s} changed nothing to repeat")
            source = self.features[s]
            only = source.body_sigs() if source.kind in KEPT_TO and not source.new_body else []
            plus = after if before is None else after.cut(before)
            minus = None if before is None else before.cut(after)
            if plus is not None and plus.volume > 1e-9:
                added.append((plus, only))
            if minus is not None and minus.volume > 1e-9:
                removed.append((minus, only))
        if not added and not removed:
            raise ValueError("the steps it repeats changed nothing to repeat")
        p = f.pattern
        kind = patterns.step_kind(p)
        if kind == "axis":
            at = self._datum_at(f.datum_ref, "axis", "its axis")
            p = dict(p, ref_point=at["point"], ref_dir=at["dir"])
        elif kind == "plane":
            at = self._datum_at(f.datum_ref, "plane", "its plane")
            p = dict(p, ref_origin=at["origin"], ref_normal=at["normal"])
        places = patterns.places(p)
        if not places:
            raise ValueError("the pattern has only the original")
        grow = [patterns.place(x, p) for p in places for x, only in added if not only]
        cut = [patterns.place(x, p) for p in places for x, only in removed if not only]
        if grow:
            part = _join(part.solids(), grow)
        if cut:
            for k, c in enumerate(cut):
                if _volume(part.intersect(c)) < 1e-9:
                    raise ValueError("the mirrored copy lands off the part" if p["type"] == "mirror"
                                     else f"copy {k // len(removed) + 2} lands off the part")
            part = part.cut(*cut)
        for steps, taken in ((added, False), (removed, True)):  # a step kept to some bodies: so are its copies
            for x, only in steps:
                for q in places if only else ():
                    solids, scale = part.solids(), max(float(part.bounding_box().diagonal), 1e-6)
                    mine = [refs.resolve_body(solids, g, scale, "the body it is kept to") for g in only]
                    copy = patterns.place(x, q)
                    if taken and not any(_volume(solids[k].intersect(copy)) > 1e-9 for k in mine):
                        raise ValueError("a copy lands off the body the cut is kept to")
                    part = self._combine(part, copy, taken, mine)
        return part.clean()

    @staticmethod
    def _picked_faces(part, f: Feature, what_value: str | None = None) -> list:
        """The faces (flat or curved) f's signatures refer to on `part`; the signatures follow them."""
        if part is None:
            raise ValueError(f"nothing to {f.kind.replace('_', ' ')}")
        if what_value and abs(f.value) < 1e-9:
            raise ValueError(f"the {what_value} must not be zero")
        if not f.ref_sigs:
            raise ValueError("no faces picked")
        topo = refs.topology(part)
        faces = []
        for k, sig in enumerate(f.ref_sigs):
            what = "its face" if len(f.ref_sigs) == 1 else f"face {k + 1} of {len(f.ref_sigs)}"
            face = refs.resolve_any_face(topo, sig, what)
            if any(face.wrapped.IsSame(g.wrapped) for g in faces):
                raise refs.RefError(f"{what} now matches the same face as another picked face")
            faces.append(face)
        f.ref_sigs = [refs.face_signature(topo, face) for face in faces]  # follow the faces
        return faces

    @staticmethod
    def _delete_faces(part, f: Feature):
        """Remove the picked faces (a fillet, a chamfer, a hole's wall, a boss...): the faces around
        them extend until they meet and close the gap."""
        faces = Document._picked_faces(part, f)
        solids = part.solids()
        per_body: dict[int, list] = {}
        for face in faces:
            k = next((k for k, s in enumerate(solids) if any(face.wrapped.IsSame(g.wrapped) for g in s.faces())), None)
            if k is None:
                raise ValueError("a picked face is on no body")
            per_body.setdefault(k, []).append(face)
        out = list(solids)
        for k, picked in per_body.items():
            body = solids[k]
            which = "that face" if len(picked) == 1 else "those faces"
            try:
                d = BRepAlgoAPI_Defeaturing()
                d.SetShape(body.wrapped)
                for face in picked:
                    d.AddFaceToRemove(face.wrapped)
                d.SetRunParallel(True)
                d.Build()
                got = [q for q in Shape.cast(d.Shape()).solids() if q.volume > 1e-9] if d.IsDone() else []
            except Exception:
                got = []
            if len(got) != 1 or not got[0].is_valid:
                raise ValueError(f"can't remove {which}: the faces around them don't meet")
            new = got[0]
            kept = any(face.wrapped.IsSame(g.wrapped) for face in picked for g in new.faces())
            if kept or (abs(new.volume - body.volume) < 1e-9 and len(new.faces()) == len(body.faces())):
                raise ValueError(f"can't remove {which}: the faces around them don't meet "
                                 "(remove the whole feature, e.g. a fillet's faces together)")
            out[k] = new
        return out[0] if len(out) == 1 else Compound(out)

    @staticmethod
    def _thread(part, f: Feature):
        """Cut an ISO thread on the picked round face (see threads.cut); other bodies stay as they are."""
        if part is None:
            raise ValueError("nothing to thread")
        if not f.thread or len(f.ref_sigs) != 1:
            raise ValueError("pick one round face")
        if f.value < 0:
            raise ValueError("the length can't be negative")
        topo = refs.topology(part)
        face = refs.resolve_any_face(topo, f.ref_sigs[0], "its face")
        f.ref_sigs = [refs.face_signature(topo, face)]
        solids = part.solids()
        k = next((k for k, s in enumerate(solids) if any(face.wrapped.IsSame(g.wrapped) for g in s.faces())), None)
        if k is None:
            raise ValueError("its face is on no body")
        rd = threads.Round(face)
        f.thread["span"] = round(rd.t1 - rd.t0, 9)  # shown as the length when threading all of it
        f.thread["external"] = rd.external
        f.thread["axis"] = [[round(float(x), 9) for x in rd.origin], [round(float(x), 9) for x in rd.dir]]
        f.thread["r"] = round(rd.r, 9)  # (where it is, for a drawing's callout)
        out = list(solids)
        out[k] = threads.cut(solids[k], face, f.thread, f.value)
        return out[0] if len(out) == 1 else Compound(out)

    def _rib(self, part, f: Feature):
        """Fill the gaps the sketch's lines close off against the part, `value` thick (see ribs)."""
        sketch = self._sketch_for_feature(f.sketch_ref, "rib")
        lines = [(sketch.points[a], sketch.points[b]) for k, (a, b) in enumerate(sketch.lines)
                 if not sketch.is_construction("l", k)]
        if not lines:
            raise ValueError("draw the rib as a line in its sketch")
        rib = ribs.rib_solid(part, sketch.plane.b123d(), lines, f.value)
        return self._combine(part, rib, False)

    def _lettering(self, part, f: Feature):
        """Letters raised on (or cut into) the picked face (see ribs)."""
        if part is None:
            raise ValueError("nothing to letter")
        if not f.lettering or len(f.ref_sigs) != 1:
            raise ValueError("pick one face")
        topo = refs.topology(part)
        face = refs.resolve_any_face(topo, f.ref_sigs[0], "its face")
        f.ref_sigs = [refs.face_signature(topo, face)]
        letters = ribs.lettering_solid(face, f.lettering)
        return self._combine(part, letters, bool(f.lettering.get("cut")))

    @staticmethod
    def _offset_faces(part, f: Feature):
        """Move each picked face `value` along its normal (> 0: out of the body, < 0: in), the faces
        around it stretching or shrinking to follow. Faces that run smoothly into a picked one (a
        fillet's chain) move with it."""
        faces = Document._picked_faces(part, f, "distance")
        solids = part.solids()
        per_body: dict[int, list] = {}
        for face in faces:
            k = next((k for k, s in enumerate(solids) if any(face.wrapped.IsSame(g.wrapped) for g in s.faces())), None)
            if k is None:
                raise ValueError("a picked face is on no body")
            per_body.setdefault(k, []).append(face)
        for face in faces:
            _round_room(face, f.value)
        out = list(solids)
        for k, picked in per_body.items():
            body = solids[k]
            how = f"{'out' if f.value > 0 else 'in'} by {abs(f.value):g} mm"
            try:
                m = BRepOffset_MakeOffset()
                m.Initialize(body.wrapped, 0.0, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection,
                             False, False)
                for face in picked:
                    m.SetOffsetOnFace(face.wrapped, f.value)
                m.MakeOffsetShape()
                moved = Shape.cast(m.Shape()) if m.IsDone() else None
                got = [] if moved is None else [q for q in moved.solids() if q.volume > 1e-9]
                ok = len(got) == 1 and got[0].is_valid
            except Exception:
                ok = False
            if not ok:
                raise ValueError(f"can't move {'that face' if len(picked) == 1 else 'those faces'} {how}: "
                                 "try a smaller distance")
            new = got[0]
            if abs(new.volume - body.volume) < 1e-9 or (new.volume > body.volume) != (f.value > 0):
                raise ValueError(f"can't move {'that face' if len(picked) == 1 else 'those faces'} {how}")
            out[k] = new
        return out[0] if len(out) == 1 else Compound(out)  # bodies stay apart

    def _tilt_face(self, part, f: Feature):
        """Turn the picked flat face `value` degrees (> 0 leans it out of the body, < 0 in), the faces
        around it following: about one of its straight edges (the one nearest f.edges[0]), or about
        construction axis f.datum_ref. About an axis off the face's plane the face's plane is turned
        about it (right-handed about the axis's direction) and the face moved onto it."""
        if abs(f.value) < 1e-9:
            raise ValueError("the angle must not be zero")
        if abs(f.value) >= 89:
            raise ValueError("the angle must be less than 89 degrees")
        face = self._one_flat_face(part, f, "tilted")
        n = np.asarray(_vec(face.normal_at(face.center())), float)
        if f.datum_ref >= 0:
            at = self._datum_at(f.datum_ref, "axis", "its axis")
            a = _unit(np.asarray(at["dir"], float))
            p = np.asarray(at["point"], float)
            c = np.asarray(_vec(face.center()), float)
            size = max(face.bounding_box().diagonal, 1.0)
            if abs(a @ n) > 1e-6 or abs((p - c) @ n) > 1e-6 * size:  # off the plane: turn the plane about it
                if np.linalg.norm(np.cross(a, n)) < 1e-6:
                    raise ValueError("turning about an axis square to the face leaves the face where it is")
                q, n2 = p + _rotate(c - p, a, f.value), _rotate(n, a, f.value)
                return self._onto_plane(part, face, q, n2, "can't turn that face about the axis: the faces around "
                                                           "it can't follow (try a smaller angle)")
            m = p
        else:
            pivot = pivot_edge(face, f.edges[0] if f.edges else None)
            if pivot is None:
                raise ValueError("the face has no straight edge to turn about")
            f.edges = [tuple(map(float, _vec(pivot @ 0.5)))]  # follow the edge
            a = _unit(np.asarray(_vec((pivot @ 1) - (pivot @ 0)), float))
            m = np.asarray(_vec(pivot @ 0.5), float)
        how = f"{'out' if f.value > 0 else 'in'} by {abs(f.value):g} deg"
        return self._turn_face(part, face, m, a, f.value, f"can't tilt that face {how}: the faces around it "
                                                          f"can't follow (try a smaller angle)")

    def _one_flat_face(self, part, f: Feature, what: str):
        if not f.ref_sigs:
            raise ValueError("pick one flat face")
        face = Document._picked_faces(part, Feature(f.kind, ref_sigs=f.ref_sigs[:1]))[0]
        if face.geom_type != GeomType.PLANE:
            raise ValueError(f"only a flat face can be {what}")
        return face

    @staticmethod
    def _body_of(part, face):
        solids = part.solids()
        k = next((k for k, s in enumerate(solids) if any(face.wrapped.IsSame(g.wrapped) for g in s.faces())), None)
        if k is None:
            raise ValueError("its face is on no body")
        return solids, k

    @staticmethod
    def _turn_face(part, face, m, a, degrees: float, failed: str):
        """Turn flat `face` about the line through m along a (on its plane) by `degrees`: > 0 moves the
        side of the face away from the line out of the body."""
        n = np.asarray(_vec(face.normal_at(face.center())), float)
        c = np.asarray(_vec(face.center()), float)
        d = np.cross(a, n)
        if (c - m) @ d < 0:
            d = -d  # from the line across the face
        solids, k = Document._body_of(part, face)
        try:
            dr = BRepOffsetAPI_DraftAngle(solids[k].wrapped)
            dr.Add(face.wrapped, gp_Dir(*map(float, d)), math.radians(-degrees),
                   gp_Pln(gp_Pnt(*map(float, m)), gp_Dir(*map(float, d))), True)
            ok = dr.AddDone()
            if ok:
                dr.Build()
                got = [q for q in Shape.cast(dr.Shape()).solids() if q.volume > 1e-9] if dr.IsDone() else []
                ok = len(got) == 1 and got[0].is_valid
        except Exception:
            ok = False
        if not ok:
            raise ValueError(failed)
        out = list(solids)
        out[k] = got[0]
        return out[0] if len(out) == 1 else Compound(out)

    def flush_target(self, part, f: Feature):
        """(point, normal) of what a flush step lines its face up with: construction plane
        f.datum_ref, or the second picked face (which must be flat)."""
        if f.datum_ref >= 0:
            o, _x, n = construction.plane_frame(self._datum_at(f.datum_ref, "plane", "its plane"))
            return o, _unit(n)
        if len(f.ref_sigs) < 2:
            raise ValueError("pick the face to line it up with, or a construction plane")
        target = Document._picked_faces(part, Feature(f.kind, ref_sigs=f.ref_sigs[1:2]))[0]
        if target.geom_type != GeomType.PLANE:
            raise ValueError("the face to line up with must be flat")
        return (np.asarray(_vec(target.center()), float),
                _unit(np.asarray(_vec(target.normal_at(target.center())), float)))

    def _flush_face(self, part, f: Feature):
        """Move (and, if need be, turn) the first picked flat face onto the plane of the second (or of
        a construction plane), `value` mm off it; the faces around it follow."""
        if part is None:
            raise ValueError("nothing to change")
        face = self._one_flat_face(part, f, "lined up")
        q, n2 = self.flush_target(part, f)
        n = np.asarray(_vec(face.normal_at(face.center())), float)
        c = np.asarray(_vec(face.center()), float)
        if abs(n2 @ n) < 1e-6:
            raise ValueError("the face can't be turned to lie on a plane square to it")
        if n2 @ n < 0:
            n2 = -n2
        return self._onto_plane(part, face, q + f.value * n2, n2,
                                "can't line that face up: the faces around it can't follow")

    def _onto_plane(self, part, face, q, n2, failed: str):
        """Move flat `face` onto the plane through q with normal n2 (facing the way the face does):
        along its normal when they are parallel, else turned about the line where the planes meet."""
        n = np.asarray(_vec(face.normal_at(face.center())), float)
        c = np.asarray(_vec(face.center()), float)
        a = np.cross(n, n2)
        if np.linalg.norm(a) < 1e-9:  # parallel: slide the face along its normal
            s = float((q - c) @ n)
            if abs(s) < 1e-7:
                raise ValueError("the face is already there")
            solid = Solid.extrude(face, Vector(*(float(v) for v in n * s)))
            return self._combine(part, solid, s < 0)
        a = _unit(a)
        # a point on both planes: the line the face turns about
        A = np.array([n, n2, a])
        m = np.linalg.solve(A, np.array([n @ c, n2 @ q, a @ c]))
        d = np.cross(a, n)
        if (c - m) @ d < 0:
            d = -d
        degrees = math.degrees(math.atan2(-(n2 @ d), n2 @ n))
        if abs(degrees) >= 89:
            raise ValueError("the face would have to turn too far (89 degrees or more)")
        return self._turn_face(part, face, m, a, degrees, failed)

    def _slide_face(self, part, f: Feature):
        """Slide the picked flat face across its own plane by f.offset (along u, v of face_frame) with
        what it bounds: a boss it tops, or a pocket it floors, moves with it (their walls must be
        square to the face). How deep the boss or pocket goes is where its shallowest wall ends."""
        if part is None:
            raise ValueError("nothing to change")
        face = self._one_flat_face(part, f, "slid")
        n = _unit(np.asarray(_vec(face.normal_at(face.center())), float))
        c = np.asarray(_vec(face.center()), float)
        u, v = face_frame(n)
        s = u * float(f.offset[0]) + v * float(f.offset[1])
        if np.linalg.norm(s) < 1e-9:
            raise ValueError("the distance must not be zero")
        solids, k = Document._body_of(part, face)
        body = solids[k]
        walls = []
        face_edges = face.edges()
        for g in body.faces():
            if g.wrapped.IsSame(face.wrapped):
                continue
            if not any(e.wrapped.IsSame(h.wrapped) for e in g.edges() for h in face_edges):
                continue
            walls.append(g)
        if not walls:
            raise ValueError("that face has nothing round it to slide with")
        lows, highs = [], []
        for g in walls:
            if g.geom_type == GeomType.PLANE:
                square = abs(float(np.asarray(_vec(g.normal_at(g.center())), float) @ n)) < 1e-6
            elif g.geom_type == GeomType.CYLINDER:
                square = abs(abs(float(_unit(np.asarray(_vec(g.axis_of_rotation.direction), float)) @ n)) - 1) < 1e-6
            else:
                square = False
            if not square:
                raise ValueError("only a face whose walls stand square to it can slide (a boss's top or a "
                                 "pocket's floor)")
            heights = [float((np.asarray(_vec(p), float) - c) @ n) for p in g.vertices()]
            lows.append(min(heights))
            highs.append(max(heights))
        size = max(body.bounding_box().diagonal, 1.0)
        if all(h < 1e-6 * size for h in highs):
            boss, depth = True, min(-x for x in lows)
        elif all(x > -1e-6 * size for x in lows):
            boss, depth = False, min(highs)
        else:
            raise ValueError("the walls round that face go both up and down from it")
        if depth < 1e-7:
            raise ValueError("the walls round that face have no height")
        tool = Solid.extrude(face, Vector(*(float(x) for x in (-n if boss else n) * depth)))
        moved = tool.moved(Location(Vector(*(float(x) for x in s))))
        try:
            new = (body - tool + moved) if boss else (body + tool - moved)
            got = [q for q in new.solids() if q.volume > 1e-9] if new is not None else []
        except Exception:
            got = []
        what = "boss" if boss else "pocket"
        if len(got) != 1 or not got[0].is_valid:
            raise ValueError(f"can't slide that face so far: the {what} would come off the body")
        out = list(solids)
        out[k] = got[0]
        return out[0] if len(out) == 1 else Compound(out)

    def _curve_face(self, part, f: Feature):
        """Replace the picked flat face with a curved one of radius |value| through its farthest points:
        a dome (f.axis "ball": part of a sphere) or a barrel (f.axis "u" or "v": part of a cylinder
        lying along that direction of face_frame), bulging out of the body (value > 0) or dished in."""
        if part is None:
            raise ValueError("nothing to change")
        face = self._one_flat_face(part, f, "curved")
        R = abs(float(f.value))
        n = _unit(np.asarray(_vec(face.normal_at(face.center())), float))
        c = np.asarray(_vec(face.center()), float)
        u, v = face_frame(n)
        pts = np.array([_vec(e @ t) for e in face.outer_wire().edges() for t in np.linspace(0, 1, 17)], float) - c
        mid = (pts @ u).max() + (pts @ u).min(), (pts @ v).max() + (pts @ v).min()
        c = c + u * mid[0] / 2 + v * mid[1] / 2  # the middle of its outline (not its centroid)
        pts = pts - (u * mid[0] / 2 + v * mid[1] / 2)
        if f.axis == "ball":
            r = float(np.max(np.linalg.norm(pts - np.outer(pts @ n, n), axis=1)))
        else:
            across = v if f.axis == "u" else u
            r = float(np.max(np.abs(pts @ across)))
        if R <= r + 1e-6:
            raise ValueError(f"the radius must be more than {r:.4g} mm (half the face's width)")
        d = math.sqrt(R * R - r * r)
        sag = R - d
        out = f.value > 0
        centre = c - n * d if out else c + n * d
        big = 2 * (R + max(face.bounding_box().diagonal, 1.0))
        if f.axis == "ball":
            curved = Solid.make_sphere(R).moved(Location(Vector(*map(float, centre))))
        else:
            a = u if f.axis == "u" else v
            start = centre - a * big / 2
            curved = Solid.make_cylinder(R, big, Plane(Vector(*map(float, start)), z_dir=Vector(*map(float, a))))
        prism = Solid.extrude(face, Vector(*(float(x) for x in (n if out else -n) * (sag * 1.5 + 1e-3))))
        solids, k = Document._body_of(part, face)
        body = solids[k]
        try:
            cap = prism & curved
            new = body + cap if out else body - cap
            got = [q for q in new.solids() if q.volume > 1e-9]
        except Exception:
            got = []
        if len(got) != 1 or not got[0].is_valid:
            raise ValueError("can't curve that face: " + ("the dish would cut through the body" if not out
                                                          else "the new surface doesn't fit"))
        out_solids = list(solids)
        out_solids[k] = got[0]
        return out_solids[0] if len(out_solids) == 1 else Compound(out_solids)

    @staticmethod
    def _shell(part, f: Feature):
        """Shell: hollow the body the picked faces are on, leaving them open, with walls `value`
        thick (> 0: inside the old outline, < 0: outside it). Thicken: grow each picked face (flat
        or curved) out by `value` (< 0: into the body)."""
        faces = Document._picked_faces(part, f, "thickness")
        if f.kind == "thicken":
            try:
                grown = [Solid.thicken(face, f.value) for face in faces]
            except Exception as e:
                raise ValueError("can't thicken that face by that much") from e
            tool = grown[0] if len(grown) == 1 else grown[0].fuse(*grown[1:])
            return _join(part.solids(), [tool]) if f.value > 0 else part.cut(tool).clean()
        solids = part.solids()
        owner = {next((k for k, s in enumerate(solids) if any(face.wrapped.IsSame(g.wrapped) for g in s.faces())),
                      None) for face in faces}
        if len(owner) != 1 or None in owner:
            raise ValueError("the open faces must all be on one body")
        k = owner.pop()
        body = solids[k]
        try:
            shelled = offset(body, -f.value, openings=faces, kind=Kind.INTERSECTION)
            ok = shelled.is_valid and shelled.volume > 1e-9
        except Exception:
            ok = False
        if not ok:
            raise ValueError(f"can't shell this body with {abs(f.value):g} mm walls (try thinner walls, "
                             "or open other faces)")
        if f.value > 0 and shelled.volume >= body.volume - 1e-9:
            raise ValueError("the walls are too thick for this body")
        rest = [s for j, s in enumerate(solids) if j != k]
        return shelled if not rest else Compound([shelled, *rest])  # bodies stay apart

    @staticmethod
    def _hole_cutter(part, f: Feature):
        """What a hole takes away: it goes into its face, placed by its distances from the face's edges (which are
        measured the first time: from the nearest edge and the nearest one across it)."""
        if part is None:
            raise ValueError("a hole needs a body to go into")
        h = f.hole
        topo = refs.topology(part)
        centre0, n0 = np.asarray(f.face[0], float), np.asarray(f.face[1], float)
        sig = next((g for g in f.ref_sigs if g.get("kind") == "face"),
                   {"kind": "face", "center": centre0.tolist(), "normal": n0.tolist()})
        face = refs.resolve_face(topo, sig, "its face")
        n = _vec(face.normal_at())
        if h.get("from") is None:
            h["from"] = holes.measure(part, centre0, n) or []
        edges = [refs.resolve_edge(topo, r["edge"], "the edge it is measured from") for r in h["from"]]
        centre = holes.place(edges, [r["dist"] for r in h["from"]], centre0, _vec(face.center()), n)
        if not refs._on_plane_face(face, centre, topo.tol):
            raise ValueError("the hole is off its face")
        # follow the face and edges: store where they are now
        f.ref_sigs = [refs.face_signature(topo, face)] + f.body_sigs()
        f.face = (tuple(map(float, centre)), tuple(map(float, n)))
        for r, e in zip(h["from"], edges):
            r["edge"] = refs.edge_signature(topo, e)
        bb = part.bounding_box()
        through = 2 * float(np.linalg.norm(_vec(bb.max) - _vec(bb.min))) + 1.0
        return holes.cutter(h, centre, n, through)

    def _hole(self, part, f: Feature):
        cutter = self._hole_cutter(part, f)
        result = self._combine(part, cutter, True, self._kept_to(part, f))
        if abs(result.volume - part.volume) < 1e-9:
            raise ValueError("the hole doesn't cut into anything")
        return result

    # -- assemblies: components and joints
    def _component(self, part, f: Feature):
        """Another project's (or a STEP file's) bodies, kept in the project, turned `angle` about
        their own middle (about X, Y or Z) and moved by `offset`, each a body of its own."""
        if not f.imported or not f.imported.get("brep"):
            raise ValueError("the component's bodies are missing from the project")
        shape = imports.unpack(f.imported["brep"])
        if f.rot_axis not in self.AXES:
            raise ValueError("a component turns about X, Y or Z")
        if abs(f.angle) > 1e-12:
            shape = shape.rotate(Axis(shape.center(), self.AXES[f.rot_axis]), f.angle)
        shape = shape.translate(Vector(*map(float, f.offset)))
        return self._apart(part, shape)

    # self._hangs while rebuilding (and _step_hangs per step): {"pairs": [(body sig, sig of the body it
    # hangs on)], "moved": [(body sig, 4x4 matrix as lists)]}: what hangs on what, and how far joints
    # have moved each body from where it was made (bodies not listed haven't moved)
    def _hang_state(self, solids, scale) -> tuple[list[tuple[int, int]], dict[int, np.ndarray]]:
        """self._hangs as body indices into `solids`: (pairs, {body: matrix}); gone bodies are left out."""
        st = self._hangs or {}
        pairs, moved = [], {}
        for child, parent in st.get("pairs", []):
            c, p = self._find_body(solids, child, scale), self._find_body(solids, parent, scale)
            if c is not None and p is not None and c != p:
                pairs.append((c, p))
        for sig, m in st.get("moved", []):
            b = self._find_body(solids, sig, scale)
            if b is not None:
                moved[b] = np.asarray(m, float)
        return pairs, moved

    def _keep_hangs(self, solids, pairs, moved) -> None:
        self._hangs = {"pairs": [(refs.body_signature(solids[c]), refs.body_signature(solids[p])) for c, p in pairs],
                       "moved": [(refs.body_signature(solids[b]), m.tolist()) for b, m in moved.items()]}

    def _follow_hangs(self, part) -> dict:
        """self._hangs after a step that isn't a joint: each entry follows its body (by signature, or
        the one body of the same volume); those whose bodies are gone are dropped."""
        if part is None:
            return {}
        solids = part.solids()
        pairs, moved = self._hang_state(solids, max(float(part.bounding_box().diagonal), 1e-6))
        self._keep_hangs(solids, pairs, moved)
        return self._hangs

    @staticmethod
    def hanging(pairs, body: int) -> list[int]:
        """`body` and every body that hangs on it, directly or through others (pairs: (child, parent))."""
        out, todo = [body], [body]
        while todo:
            b = todo.pop()
            for c, p in pairs:
                if p == b and c not in out:
                    out.append(c)
                    todo.append(c)
        return out

    def joint_axis(self, f: Feature) -> tuple[np.ndarray, np.ndarray]:
        at = self._datum_at(f.datum_ref, "axis", "its axis")
        return np.asarray(at["point"], float), _unit(np.asarray(at["dir"], float))

    @staticmethod
    def _turn_matrix(p, a, degrees: float, slide: float) -> np.ndarray:
        """Turning `degrees` about the line through p along unit a, then sliding `slide` along it."""
        t = math.radians(degrees)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = p - R @ p + a * slide
        return m

    @staticmethod
    def _moved_by(solid, m: np.ndarray):
        if np.allclose(m, np.eye(4), atol=1e-12):
            return solid
        from OCP.TopLoc import TopLoc_Location
        from OCP.gp import gp_Trsf
        t = gp_Trsf()
        t.SetValues(*(float(m[r, c]) for r in range(3) for c in range(4)))
        return solid.moved(Location(TopLoc_Location(t)))

    def _joint(self, part, f: Feature):
        """Joint: its body (ref_sigs[0]) and everything that hangs on it turn `angle` about the joint's
        axis (hinge, cylindrical) and slide `value` along it (slider, cylindrical); a fixed joint
        turns and slides nothing. From here on the body hangs on joint["parent"] (if given), so a joint
        that moves the parent moves it too; and it first follows the parent as far as joints have
        moved the parent already, keeping where it was put beside it. Bodies are kept apart."""
        if part is None:
            raise ValueError("nothing to join")
        j = f.joint or {}
        kind = j.get("type", "fixed")
        if kind not in JOINTS:
            raise ValueError(f"unknown joint {kind!r}")
        solids = part.solids()
        scale = max(float(part.bounding_box().diagonal), 1e-6)
        if not f.ref_sigs:
            raise ValueError("no body picked")
        child = refs.resolve_body(solids, f.ref_sigs[0], scale, "its body")
        parent = None
        if j.get("parent") and kind != "mate":  # (a mate's is the body of what it goes on)
            parent = refs.resolve_body(solids, j["parent"], scale, "the body it hangs on")
            if parent == child:
                raise ValueError("a body can't hang on itself")
        mate_faces = mate_axes = None
        if kind == "mate" and j.get("on") == "axis":  # it hangs on the body of the axis it goes on
            mate_axes, parent = self._mate_axes(part, f, child)
        elif kind == "mate":  # it hangs on the body of the face it goes on
            mate_faces = self._mate_faces(part, f, child)
            parent = Document._body_of(part, mate_faces[1])[1]
        pairs, moved = self._hang_state(solids, scale)
        subtree = self.hanging(pairs, child)
        if parent is not None and parent in subtree:
            raise ValueError("the body it would hang on already hangs on it")
        self._couple(f, kind)
        turn = f.angle if kind in ("hinge", "cylindrical") else 0.0
        slide = f.value if kind in ("slider", "cylindrical") else 0.0
        for what, v in (("angle", turn), ("value", slide)):
            lo, hi = j.get(f"lo_{what}"), j.get(f"hi_{what}")
            if (lo is not None and v < lo - 1e-9) or (hi is not None and v > hi + 1e-9):
                unit = "°" if what == "angle" else " mm"
                raise ValueError(f"{'turned' if what == 'angle' else 'slid'} {v:g}{unit}, past its limits "
                                 f"({'…' if lo is None else f'{lo:g}'} to {'…' if hi is None else f'{hi:g}'})")
        eye = np.eye(4)
        catch_up = eye  # follow the parent as far as it has moved since it was made
        if parent is not None and (child, parent) not in pairs:
            catch_up = moved.get(parent, eye) @ np.linalg.inv(moved.get(child, eye))
        motion = eye
        if mate_axes is not None:
            motion = self._mate_on_axis(f, mate_axes, catch_up)
        elif kind == "mate":
            motion = self._mate(f, mate_faces, catch_up)
        elif kind != "fixed":
            p, a = self.joint_axis(f)
            motion = self._turn_matrix(p, a, turn, slide)
        m = motion @ catch_up
        out = list(solids)
        for b in subtree:
            out[b] = self._moved_by(solids[b], m)
            moved[b] = m @ moved.get(b, eye)
        f.ref_sigs = [refs.body_signature(solids[child])] + f.ref_sigs[1:]  # follow (where it was picked up)
        if parent is not None:
            j["parent"] = refs.body_signature(solids[parent])
        pairs = [(c, q) for c, q in pairs if c != child] + ([(child, parent)] if parent is not None else [])
        self._keep_hangs(out, pairs, moved)
        return self._bodies(out)

    def sheet_face(self, f: Feature):
        """A sheet metal step's outline: (its sketch's one closed region, in the sketch's coordinates;
        the sketch)."""
        if not f.sheet:
            raise ValueError("no sheet metal settings")
        sketch = self._sketch_for_feature(f.sketch_ref, "sheet metal outline")
        faces = sketch.profile_faces(f.profiles)
        if len(faces) != 1:
            raise ValueError("sheet metal needs a sketch with one closed outline (pick one region)")
        return faces[0], sketch

    def sheet_solid(self, f: Feature):
        from . import sheet_metal
        face, sketch = self.sheet_face(f)
        return sketch.plane.b123d().from_local_coords(sheet_metal.build(face, f.sheet))

    def flat_pattern(self, i: int) -> dict:
        """Sheet metal step i unfolded (see sheet_metal.flat_pattern), in its sketch's coordinates."""
        from . import sheet_metal
        f = self.features[i]
        if f.kind != "sheet":
            raise ValueError(f"step {i} isn't sheet metal")
        face, _sketch = self.sheet_face(f)
        return sheet_metal.flat_pattern(face, f.sheet)

    def _couple(self, f: Feature, kind: str) -> None:
        """A coupled joint's turn or slide from the joint it follows (or, a screw, from its own turn);
        written into the step so it shows and drives like the rest. See Feature.joint."""
        j = f.joint or {}
        couple = j.get("couple")
        if not couple:
            return
        if couple not in COUPLINGS:
            raise ValueError(f"unknown coupling {couple!r}")
        ratio = float(j.get("ratio", 1.0))
        turns, slides = kind in ("hinge", "cylindrical"), kind in ("slider", "cylindrical")
        if couple == "screw":
            if kind != "cylindrical":
                raise ValueError("a screw is a cylindrical joint (it turns and slides)")
            f.value = f.angle / 360.0 * ratio
            return
        k = j.get("follows")
        mine = next((i for i, g in enumerate(self.features) if g is f), None)
        if not isinstance(k, int) or not 0 <= k < len(self.features) or mine is None or k >= mine:
            raise ValueError("the joint it follows is gone (or comes after it)")
        lead = self.features[k]
        lk = (lead.joint or {}).get("type") if lead.kind == "joint" else None
        if k in self.errors:
            raise ValueError(f"the joint it follows (step {k}) failed")
        l_turns, l_slides = lk in ("hinge", "cylindrical"), lk in ("slider", "cylindrical")
        if couple == "gear":
            if not (turns and l_turns):
                raise ValueError("gears turn: both joints must be hinges (or cylindrical)")
            f.angle = ratio * lead.angle
        elif turns and not slides and l_slides:  # a rack that slides turns the pinion (a hinge)
            if abs(ratio) < 1e-12:
                raise ValueError("the rack's travel for a turn can't be 0")
            f.angle = lead.value / ratio * 360.0
        elif slides and l_turns:  # a pinion that turns slides the rack
            f.value = lead.angle / 360.0 * ratio
        else:
            raise ValueError("a rack and pinion couples a turning joint and a sliding one")

    def _mate_faces(self, part, f: Feature, child: int) -> list:
        """A mate's two flat faces: its body's (ref_sigs[1]) and the one it goes on (ref_sigs[2])."""
        if len(f.ref_sigs) < 3:
            raise ValueError("pick a flat face on each of two bodies")
        topo = refs.topology(part)
        faces = []
        for k, what in ((1, "its face"), (2, "the face it goes on")):
            face = refs.resolve_any_face(topo, f.ref_sigs[k], what)
            if face.geom_type != GeomType.PLANE:
                raise ValueError(f"{what} must be flat")
            faces.append(face)
        f.ref_sigs[1:3] = [refs.face_signature(topo, g) for g in faces]  # follow them
        if Document._body_of(part, faces[0])[1] != child:
            raise ValueError("its face isn't on the body that moves")
        if Document._body_of(part, faces[1])[1] == child:
            raise ValueError("the two faces are on the same body")
        return faces

    def _mate(self, f: Feature, faces: list, catch_up: np.ndarray) -> np.ndarray:
        """A mate's motion: the body's face turned onto the other face's plane, face to face (normals
        opposed) or flush (the same way), `value` off it and spun `angle` about its normal; it slides
        only along that normal, so it stays where it was across the face."""
        c1 = np.asarray(_vec(faces[0].center()), float)
        n1 = _unit(np.asarray(_vec(faces[0].normal_at(faces[0].center())), float))
        c1 = (catch_up @ np.append(c1, 1.0))[:3]
        n1 = _unit(catch_up[:3, :3] @ n1)
        c2 = np.asarray(_vec(faces[1].center()), float)
        n2 = _unit(np.asarray(_vec(faces[1].normal_at(faces[1].center())), float))
        want = n2 if (f.joint or {}).get("facing") == "flush" else -n2
        align = self._align_matrix(c1, n1, want)
        spin = self._turn_matrix(c1, _unit(want), f.angle, 0.0)
        move = np.eye(4)
        move[:3, 3] = n2 * (float(f.value) - float((c1 - c2) @ n2))
        return move @ spin @ align

    def _align_matrix(self, c, n, want) -> np.ndarray:
        """The turn about point c that takes unit direction n to unit direction want (the least turn)."""
        axis = np.cross(n, want)
        if np.linalg.norm(axis) < 1e-9:  # already that way, or the opposite way round
            if n @ want > 0:
                return np.eye(4)
            helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
            return self._turn_matrix(c, _unit(np.cross(n, helper)), 180.0, 0.0)
        degrees = math.degrees(math.atan2(np.linalg.norm(axis), float(n @ want)))
        return self._turn_matrix(c, _unit(axis), degrees, 0.0)

    @staticmethod
    def mate_axis_of(shape) -> tuple[np.ndarray, np.ndarray, bool]:
        """(point, unit direction, whether the point is a definite place along it) of what an axis mate
        lines up: a round face's axis, a circular edge's axis through its centre (a definite place), or
        a straight edge. Raises ValueError for anything else."""
        if isinstance(shape, Face):
            if shape.geom_type not in (GeomType.CYLINDER, GeomType.CONE):
                raise ValueError("a face to line up must be round (a pin or a hole)")
            p, d = construction._round_axis(shape)
            return np.asarray(p, float), _unit(d), False
        circle = refs._circle(shape)
        if circle is not None:
            return np.asarray(circle[0], float), _unit(circle[1]), True
        d = refs._line_dir(shape)
        if d is None:
            raise ValueError("an edge to line up must be straight or round")
        return np.asarray(_vec(shape @ 0.5), float), _unit(d), False

    @staticmethod
    def _body_holding(part, shape) -> int:
        """Which body of part a face or an edge is on."""
        solids = part.solids()
        pieces = (lambda s: s.faces()) if isinstance(shape, Face) else (lambda s: s.edges())
        k = next((k for k, s in enumerate(solids) if any(shape.wrapped.IsSame(g.wrapped) for g in pieces(s))), None)
        if k is None:
            raise ValueError("what it lines up is on no body")
        return k

    def _mate_axes(self, part, f: Feature, child: int) -> tuple[list, int]:
        """An axis mate's two axes (mate_axis_of): its body's (ref_sigs[1]) and the one it goes on
        (ref_sigs[2], each a round face or an edge), and the body that one is on."""
        if len(f.ref_sigs) < 3:
            raise ValueError("pick a round face or an edge on each of two bodies")
        topo = refs.topology(part)
        found, axes, bodies = [], [], []
        for k, what in ((1, "what it lines up"), (2, "what it goes on")):
            sig = f.ref_sigs[k]
            if sig.get("kind") == "edge":
                g = refs.resolve_edge(topo, sig, what)
                found.append(refs.edge_signature(topo, g))
            else:
                g = refs.resolve_any_face(topo, sig, what)
                found.append(refs.face_signature(topo, g))
            axes.append(self.mate_axis_of(g))
            bodies.append(self._body_holding(part, g))
        f.ref_sigs[1:3] = found  # follow them
        if bodies[0] != child:
            raise ValueError("what it lines up isn't on the body that moves")
        if bodies[1] == child:
            raise ValueError("the two are on the same body")
        return axes, bodies[1]

    def _mate_on_axis(self, f: Feature, axes: list, catch_up: np.ndarray) -> np.ndarray:
        """An axis mate's motion (a pin in a hole): the body's axis turned onto the other one, pointing
        the same way or the opposite way ("facing": "same" | "opposite"), spun `angle` about it and
        slid `value` along it. When both are circular edges their centres meet; otherwise the body
        stays where it was along the axis."""
        (c1, n1, at1), (c2, n2, at2) = axes
        c1 = (catch_up @ np.append(c1, 1.0))[:3]
        n1 = _unit(catch_up[:3, :3] @ n1)
        want = -n2 if (f.joint or {}).get("facing") == "opposite" else n2
        align = self._align_matrix(c1, n1, want)
        spin = self._turn_matrix(c1, want, f.angle, 0.0)
        gap = c2 - c1
        if not (at1 and at2):
            gap = gap - n2 * float(gap @ n2)  # onto the line, no further along it
        move = np.eye(4)
        move[:3, 3] = gap + n2 * float(f.value)
        return move @ spin @ align

    def hangs(self) -> list[tuple[int, int]]:
        """What hangs on what in the model as it is: (body, body it hangs on) indices."""
        if self.part is None or not self._step_hangs:
            return []
        keep = self._hangs
        try:
            self._hangs = self._step_hangs[min(self.applied, len(self._step_hangs)) - 1]
            solids = self.part.solids()
            return self._hang_state(solids, max(float(self.part.bounding_box().diagonal), 1e-6))[0]
        finally:
            self._hangs = keep


    @staticmethod
    def _combine(part, solid, cut, only=None):
        """`solid` joined to the part or cut from it; `only`: the bodies it may change (their numbers), the
        others staying as they are even where it goes through them."""
        if part is None:
            if cut:
                raise ValueError("cut needs an existing body")
            return solid
        if only is None:
            return part.cut(solid).clean() if cut else _join(part.solids(), [solid])
        solids = part.solids()
        if cut:
            out = [x for k, s in enumerate(solids) for x in ([s] if k not in only else s.cut(solid).clean().solids())]
        else:
            joined = _join([solids[k] for k in only], [solid])
            out = [s for k, s in enumerate(solids) if k not in only] + list(joined.solids())
        if not out:
            raise ValueError("nothing is left")
        return Document._bodies(out)

    # -- files
    def to_dict(self) -> dict:
        return {"format": "rcad", "version": FORMAT_VERSION, "units": self.units,
                "features": [f.to_dict() for f in self.features],
                "variables": self.variables, "rollback": self.rollback,
                **({"folders": {k: dict(v) for k, v in self.folders.items()}} if self.folders else {}),
                **({"looks": [dict(lk) for lk in self.looks]} if self.looks else {}),
                **({"muted_lines": copy.deepcopy(self.muted)} if self.muted else {}),
                **({"views": {k: dict(v) for k, v in self.views.items()}} if self.views else {}),
                **({"drawings": [dict(s) for s in self.drawings]} if self.drawings else {}),
                **({"macros": dict(self.macros)} if self.macros else {}),
                **({"exploded": {"spread": self.exploded, "along": self.explode_along}} if self.exploded else {}),
                **({"variants": {k: dict(v) for k, v in self.variants.items()}, "variant": self.variant}
                   if self.variants else {}),
                **({"materials": {k: dict(v) for k, v in self.materials.items()}} if self.materials else {})}

    def save(self, path: str, backup: bool = True) -> None:
        """Write the project so a crash or a full disk can never leave a half-written file: the
        previous version stays whole until the new one is complete (and is kept as path.bak)."""
        atomic_write(path, json.dumps(self.to_dict(), indent=1), backup=backup)

    @staticmethod
    def load(path: str, rebuild: bool = True) -> "Document":
        with open(path, encoding="utf-8") as fh:
            return Document.from_dict(json.load(fh), rebuild)

    @staticmethod
    def from_dict(d: dict, rebuild: bool = True) -> "Document":
        """A document from its saved form (a project file's contents), rebuilt unless told not to."""
        if d.get("format") != "rcad" or d.get("version", 0) > FORMAT_VERSION:
            raise ValueError("not an rCad project (or saved by a newer version)")
        doc = Document([Feature.from_dict(f) for f in d["features"]], units=d.get("units", "mm"))
        if doc.units not in UNITS:
            raise ValueError(f"unknown units {doc.units!r}")
        doc.variables = d.get("variables", {})
        doc.looks = [dict(lk) for lk in d.get("looks", []) if isinstance(lk, dict) and "sig" in lk]
        doc.set_muted(d.get("muted_lines"))
        views = d.get("views", {})
        doc.views = {str(k): dict(v) for k, v in views.items()
                     if isinstance(v, dict) and {"target", "dist", "right", "up", "back"} <= set(v)} \
            if isinstance(views, dict) else {}
        sheets = d.get("drawings", [])
        doc.drawings = [dict(s) for s in sheets if isinstance(s, dict)] if isinstance(sheets, list) else []
        macros = d.get("macros", {})
        doc.macros = {str(k): v for k, v in macros.items() if isinstance(v, str)} if isinstance(macros, dict) else {}
        ex = d.get("exploded")
        if isinstance(ex, dict):
            try:
                doc.exploded = max(0.0, float(ex.get("spread", 0.0)))
            except (TypeError, ValueError):
                doc.exploded = 0.0
            doc.explode_along = ex.get("along") if ex.get("along") in EXPLODE_ALONG else "out"
        doc.set_variants(d.get("variants"), d.get("variant"))
        doc.set_materials(d.get("materials"))
        rollback = d.get("rollback")
        doc.set_rollback(rollback if isinstance(rollback, int) else None)
        doc.set_folders(d.get("folders"))
        if not isinstance(doc.variables, dict):
            doc.variables = {}
        for f in doc.features:
            if f.kind == "sketch" and f.sketch is not None:
                f.sketch.variables = doc.variables
        if rebuild:
            doc.rebuild()
        return doc

    def export_variants(self, folder: str, base: str, ext: str, names=None) -> list[tuple[str, str, str]]:
        """Export each variant (or those named) as its own file, folder/base-variant.ext, built from a
        copy of the project (this one isn't changed). [(variant, path written or "" when it couldn't be,
        "" or what went wrong)]."""
        out = []
        for name in (list(self.variants) if names is None else names):
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name).strip("_") or "variant"
            path = os.path.join(folder, f"{base}-{safe}.{ext.lstrip('.')}")
            try:
                other = Document.from_dict(self.to_dict(), rebuild=False)
                other.use_variant(name)
                other.rebuild(0)
                if other.part is None:
                    raise ValueError("it has no bodies")
                other.export(path)
                first = min(other.errors) if other.errors else None
                failed = f"step {first} failed ({other.errors[first]})" if first is not None else ""
                out.append((name, path, failed))
            except (ValueError, KeyError, OSError) as e:
                out.append((name, "", str(e) or type(e).__name__))
        return out

    def export(self, path: str) -> None:
        if self.part is None:
            raise ValueError("Nothing to export")
        if path.lower().endswith((".step", ".stp")):
            export_step(self.part, path)
        elif path.lower().endswith(".3mf"):
            self._export_3mf(path)
        else:
            export_stl(self.part, path)

    def _export_3mf(self, path: str) -> None:
        """Each body as its own object, named "Body N" (as the selection names it) with its colour,
        in millimetres: slicers keep the parts apart and can print them in their colours."""
        with imports.locale_kept():
            self._write_3mf(path)

    def _write_3mf(self, path: str) -> None:
        import copy
        import warnings
        from build123d import Color, Mesher
        looks = self.body_looks()
        bodies = []
        for i, solid in enumerate(self.part.solids()):
            body = copy.copy(solid)
            body.label = f"Body {i + 1}"
            look = looks.get(i)
            if look is not None and look.get("color") is not None:
                body.color = Color(*look["color"], look.get("alpha", 1.0))
            bodies.append(body)
        mesher = Mesher()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # its notes about the mesh; a bad mesh still raises
            mesher.add_shape(bodies, linear_deflection=0.001, angular_deflection=0.1)
        tmp = path + ".tmp.3mf"
        mesher.write(tmp)
        os.replace(tmp, path)  # never a half-written file


def interference(part, tol: float = 1e-6) -> list[tuple[int, int, float]]:
    """(body, body, volume) for each two bodies of `part` that overlap (touching isn't overlapping)."""
    if part is None:
        return []
    solids = part.solids()
    boxes = [s.bounding_box() for s in solids]
    out = []
    for i in range(len(solids)):
        for k in range(i + 1, len(solids)):
            a, b = boxes[i], boxes[k]
            if (a.min.X > b.max.X or b.min.X > a.max.X or a.min.Y > b.max.Y or b.min.Y > a.max.Y
                    or a.min.Z > b.max.Z or b.min.Z > a.max.Z):
                continue
            try:
                common = solids[i].intersect(solids[k])
                v = sum(float(s.volume) for s in common.solids()) if common is not None else 0.0
            except Exception:
                continue
            if v > tol * max(1.0, min(float(solids[i].volume), float(solids[k].volume))):
                out.append((i, k, v))
    return out
