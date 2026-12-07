"""The built-in tutorials (Tools → 🎓 Tutorials…): a card over the view walks through one of rCad's
major features a step at a time. Each step says what to do and why, lights up the ribbon button it
names (switching to its tab), and moves on by itself once it is done; Back and Skip move by hand, ✕
stops. A tutorial starts in a new project of its own: the first draws from an empty sketch, the others
start from a part made for them, so each can be done alone and in any order. Those finished are ticked
in the list (kept between runs), and the last card offers the next one.

What a step checks is the project (a step of the right kind, built without an error, kept with ✓),
or for the tools that only show something (a section, an analysis, a drawing, an export) that the
tool was opened: they call `tutorial_note(name)`."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QToolButton, QVBoxLayout, QWidget)

CHECK_MS = 300  # how often the current step is checked
ADVANCE_MS = 900  # how long "Done" shows before the next step


@dataclass
class Step:
    title: str
    text: str
    done: Callable  # done(window, start) -> bool; `start` is what begin(window) noted when the step began
    begin: Callable = lambda w: None
    tip: str = ""  # why, or a shortcut: shown smaller under the text
    where: str = ""  # "page/Tab/Tool": the ribbon button to light up ("page//Tool": one at the right)


@dataclass
class Tutorial:
    key: str
    title: str
    blurb: str
    steps: list[Step]
    setup: Callable = None  # setup(window): the project it starts from (None: a new one, in its sketch)
    outro: str = ""


# -- what the steps check
def _sketch(w):
    return w.sketch if w.mode == "sketch" and 0 <= w.sketch_index < len(w.doc.features) else None


def _quiet(w) -> bool:
    """No tool settings bar is open (the step was kept with ✓ or Enter)."""
    return w._session is None


def _count(w) -> int:
    return len(w.doc.features)


def _new_steps(w, start, kind, test=lambda f: True) -> bool:
    return _quiet(w) and any(f.kind == kind and test(f) and i not in w.doc.errors
                             for i, f in enumerate(w.doc.features) if i >= (start or 0))


def _constraints(w) -> int:
    sk = _sketch(w)
    return len(sk.constraints) if sk is not None else 0


def _new_constraint(w, start, kinds, valued=False) -> bool:
    sk = _sketch(w)
    if sk is None:
        return False
    return _quiet(w) and any(c.kind in kinds and (not valued or c.value is not None)
                             for c in sk.constraints[start or 0:])


def _sized(w, start) -> bool:
    sk = _sketch(w)
    return sk is not None and sum(c.value is not None and c.kind in ("distance", "spacing")
                                  for c in sk.constraints) >= 2


def _seen(name: str) -> Callable:
    return lambda w, s: name in w._tutorial_seen


def _variables(w):
    return dict(w.doc.variables)


# -- the projects the tutorials start from
def _block(w, size=(80.0, 50.0, 12.0), holes=(), pin=None):
    """A block (and round holes through it, and a pin of its own beside it), in the model."""
    from .kernel import Document, Feature
    from .settings_dialog import new_units
    from .sketch import Sketch, standard_plane
    x, y, z = size
    base = Sketch(standard_plane("XY"))
    base.add_rect(0, 0, x, y)
    base.solve()
    # (its sketches hidden: one drawn on a face would take the clicks meant for that face)
    feats = [Feature("sketch", "Outline", sketch=base, visible=False), Feature("extrude", "Block", sketch_ref=0, value=z)]
    if holes:
        sk = Sketch(standard_plane("XY"))
        for (u, v, r) in holes:
            sk.add_circle(sk.add_point(u, v), r)
        sk.solve()
        feats += [Feature("sketch", "Holes", sketch=sk, visible=False),
                  Feature("extrude", "Holes cut", sketch_ref=len(feats), value=z, cut=True)]
    if pin is not None:
        u, v, r, h = pin
        sk = Sketch(standard_plane("XY"))
        sk.add_circle(sk.add_point(u, v), r)
        sk.solve()
        feats += [Feature("sketch", "Pin outline", sketch=sk, visible=False),
                  Feature("extrude", "Pin", sketch_ref=len(feats), value=h, new_body=True)]
    w._load(Document(feats, units=new_units()), None)


def _rectangle_sketch(w):
    """A sized rectangle sketch, left in the model (for sheet metal)."""
    from .kernel import Document, Feature
    from .settings_dialog import new_units
    from .sketch import Sketch, standard_plane
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 80, 50)
    sk.solve()
    w._load(Document([Feature("sketch", "Outline", sketch=sk)], units=new_units()), None)


def _sketched_block(w):
    """A block from a rectangle sized 60 × 40 by two dimensions (for variables)."""
    from .kernel import Document, Feature
    from .settings_dialog import new_units
    from .sketch import Constraint, Sketch, standard_plane
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 60, 40)
    a, b = sk.lines[0], sk.lines[1]
    sk.constraints += [Constraint("distance", [a[0], a[1]], value=60.0),
                       Constraint("distance", [b[0], b[1]], value=40.0)]
    sk.solve()
    w._load(Document([Feature("sketch", "Outline", sketch=sk, visible=False),
                      Feature("extrude", "Block", sketch_ref=0, value=10.0)], units=new_units()), None)


# -- the tutorials
FIRST = Tutorial("first", "A first part",
                 "Sketch a rectangle, size it, extrude it, round an edge, cut a hole and save: the way every "
                 "part in rCad is made.", [
    Step("Draw a rectangle",
         "You're in a sketch on the XY plane, looking down at it. Press <b>R</b> (or Rectangle in Draw) and "
         "click two opposite corners.",
         lambda w, s: (sk := _sketch(w)) is not None and bool(sk.regions()),
         tip="A sketch is flat: lines, arcs and circles on a plane. A closed shape in it is a region, "
             "the part that can become solid.",
         where="sketch/Draw/Rectangle"),
    Step("Give it a size",
         "Click the rectangle's bottom line, press <b>D</b>, type <b>40</b> and Enter. Then click a side, "
         "<b>D</b>, <b>30</b>, Enter.",
         _sized,
         tip="Units and maths work in every number field: <code>1.5in</code>, <code>60/2</code>. A dimension "
             "holds its size when you drag the rest of the sketch.",
         where="sketch/Constrain/Distance"),
    Step("Leave the sketch",
         "Click <b>✓ Exit sketch</b> at the right of the ribbon (or right-click on empty space). The view "
         "swings round so you see it in 3D.",
         lambda w, s: w.mode == "model",
         tip="Drag to orbit, Shift+drag (or the middle button) to pan, the wheel to zoom. The cube in the "
             "corner turns to a standard view.",
         where="sketch//Exit sketch"),
    Step("Extrude it",
         "Click inside the rectangle: an arrow appears. Drag it up and let go, or while you drag type "
         "<b>10</b> and press Enter.",
         lambda w, s: _new_steps(w, s, "extrude") and w.doc.part is not None,
         _count,
         tip="Or press <b>E</b>, type 10 and Enter. Each thing you do is a step in the History on the left; a "
             "step can be changed later and everything after it follows.",
         where="model/Create/Extrude"),
    Step("Round an edge",
         "Click one of the top edges, then <b>Fillet</b> in the buttons beside it. Type <b>3</b> and Enter.",
         lambda w, s: _new_steps(w, s, "fillet"),
         _count,
         tip="Resting on a button first shows what it would do. Dragging an edge across itself rounds it "
             "too: toward the body fillets, away from it bevels.",
         where="model/Modify/Fillet"),
    Step("Sketch on the top",
         "Click the top face, then <b>✏️ Sketch</b> beside it. Press <b>C</b> and click a centre, then a "
         "point on the circle's edge.",
         lambda w, s: (sk := _sketch(w)) is not None and w.sketch_index >= s and bool(sk.circles),
         _count,
         tip="A sketch on a face moves with it: make the block taller and the circle stays on top.",
         where="model/Sketch/On a face"),
    Step("Cut a hole",
         "<b>✓ Exit sketch</b>, click inside the circle and drag the arrow <i>down</i> into the part (in "
         "cuts, out adds). Type <b>-10</b> (down 10 mm) to go right through, then Enter.",
         lambda w, s: _new_steps(w, s, "extrude", lambda f: f.cut or f.resolved_cut is True),
         _count,
         tip="Add · Cut · New body beside the size says what the drag will do; click it to choose.",
         where="sketch//Exit sketch"),
    Step("Save it",
         "Press <b>Ctrl+S</b> and pick a name. Any step can be changed later: double-click it in the "
         "History on the left.",
         lambda w, s: w.path is not None and not w.dirty,
         tip="Unsaved work is copied every minute too, and offered back after a crash (Settings sets how "
             "often)."),
], outro="That's a first part. <b>?</b> or <b>F1</b> lists the keys; the next tutorials each take one "
         "part of rCad further.")

SKETCHING = Tutorial("sketch", "Sketching and constraints",
                     "Draw an outline with lines, then pin it down with relations and dimensions, a circle, "
                     "and construction lines.", [
    Step("Draw an outline",
         "Press <b>L</b> and click four or five corners, then click the first one again to close it.",
         lambda w, s: (sk := _sketch(w)) is not None and len(sk.lines) >= 3 and bool(sk.regions()),
         tip="Lines drawn nearly level or upright snap to it, and a small H or V mark shows the relation "
             "rCad added. Esc or a right-click ends a line.",
         where="sketch/Draw/Line"),
    Step("Make two sides equal",
         "Press <b>Esc</b> to stop drawing, click one side, Ctrl+click another, then <b>Equal</b> in "
         "Constrain.",
         lambda w, s: _new_constraint(w, s, ("equal",)),
         _constraints,
         tip="A relation says how things stand to each other without a number: parallel, perpendicular, "
             "equal, tangent. The = mark beside each side shows it.",
         where="sketch/Constrain/Equal"),
    Step("Set an angle",
         "Click two sides that meet (Ctrl+click the second), then <b>Angle</b> in Constrain. Type <b>100</b> "
         "and Enter.",
         lambda w, s: _new_constraint(w, s, ("angle",), valued=True),
         _constraints,
         tip="Dragging a corner afterwards shows what is still free to move: whatever a constraint holds "
             "stays put. A size that would repeat what other constraints already say is refused, in red.",
         where="sketch/Constrain/Angle"),
    Step("Size a side",
         "Click a side, press <b>D</b>, type <b>50</b> and Enter.",
         lambda w, s: _new_constraint(w, s, ("distance", "spacing"), valued=True),
         _constraints,
         tip="Double-click a dimension to change it later. A variable works here too (see Variables).",
         where="sketch/Constrain/Distance"),
    Step("Add a sized circle",
         "Press <b>C</b>, click a centre inside the outline and then its edge. Press <b>Esc</b>, click the "
         "circle, <b>D</b>, type <b>12</b> and Enter: that's its diameter.",
         lambda w, s: _new_constraint(w, s, ("diameter", "radius"), valued=True),
         _constraints,
         tip="A circle inside a closed outline makes a hole in its region: extruded, it comes out as a "
             "plate with a hole through it.",
         where="sketch/Draw/Circle"),
    Step("Draw a construction line",
         "Draw a line across the outline (L), press <b>Esc</b>, select it and press <b>Q</b>. It turns "
         "dashed.",
         lambda w, s: (sk := _sketch(w)) is not None and any(k == "l" for k, _i in sk.construction),
         tip="Construction lines are for lining things up (a centre line, a mirror line): they're never "
             "part of a region, so they don't split the shape.",
         where="sketch/Modify/Construction"),
    Step("Mirror about it",
         "Click the dashed line, then <b>Symmetry</b>, then click two corners (or a point and its partner) "
         "and Symmetry again.",
         lambda w, s: _new_constraint(w, s, ("symmetry",)),
         _constraints,
         tip="Symmetry keeps the two sides matching as you change either one.",
         where="sketch/Constrain/Symmetry"),
], outro="A sketch with relations and dimensions keeps its shape as you change it. Constrain → Show "
         "constraint marks hides the marks; a mark clicked and Delete removes its constraint.")

REVOLVE = Tutorial("revolve", "Turned parts: revolve",
                   "Draw half a profile beside an axis and turn it round into a solid, then change how far "
                   "it turns and hollow it out.", [
    Step("Draw half the profile",
         "Draw a closed outline to the <b>right</b> of the upright axis (the green line through the "
         "middle), not crossing it: half of a cup or a knob, as if cut down its middle.",
         lambda w, s: (sk := _sketch(w)) is not None and bool(sk.regions()),
         tip="The profile turns about the sketch's V axis (upright on the screen). A side drawn on the axis "
             "makes a solid middle; a gap from it makes a ring.",
         where="sketch/Draw/Line"),
    Step("Leave the sketch",
         "Click <b>✓ Exit sketch</b>.",
         lambda w, s: w.mode == "model",
         where="sketch//Exit sketch"),
    Step("Revolve it",
         "Create → <b>Revolve</b>: it turns the last sketch a full circle. Look round it, then ✓ or Enter.",
         lambda w, s: _new_steps(w, s, "revolve") and w.doc.part is not None,
         _count,
         tip="Axis picks U or V of the sketch, or a construction axis; Pitch turns it into a coil.",
         where="model/Create/Revolve"),
    Step("Open it up",
         "Double-click the Revolve step in the History, set <b>Angle</b> to <b>270</b>, then ✓.",
         lambda w, s: _quiet(w) and any(f.kind == "revolve" and abs(f.value) < 359.9 for f in w.doc.features),
         tip="Every step opens again like this; the steps after it are built again from the new shape."),
    Step("Hollow it",
         "Click the flat face where the turn now stops (the other one has the sketch on it, and a click "
         "there picks the sketch), then Modify → <b>Shell</b>. Set the wall to <b>2</b> and ✓.",
         lambda w, s: _new_steps(w, s, "shell"),
         _count,
         tip="The faces you select are left open; Ctrl+click for more than one.",
         where="model/Modify/Shell"),
], outro="Revolve makes anything turned on a lathe: shafts, knobs, bottles. Sweep and Loft (in Create) make "
         "shapes along a path and between sections.")

HOLES = Tutorial("holes", "Holes, patterns and threads",
                 "Drill a screw hole, repeat it in a row, mirror it across the part and give it a thread.", [
    Step("Drill a hole",
         "Click the top face near its left end, where the first hole goes, then Modify → <b>Hole</b>. Pick a "
         "size (M6, say) and the type, then ✓.",
         lambda w, s: _new_steps(w, s, "hole"),
         _count,
         tip="A hole knows its standard: clearance or tap drill, counterbore or countersink, through or to a "
             "depth. It is placed where you clicked.",
         where="model/Modify/Hole"),
    Step("Repeat it in a row",
         "Click the hole's rim (its round top edge), then Modify → <b>Pattern</b>. Set Count <b>3</b> and "
         "Spacing <b>20</b>, and ✓.",
         lambda w, s: _new_steps(w, s, "pattern", lambda f: f.pattern and f.pattern.get("type") != "mirror"),
         _count,
         tip="A pattern repeats a step, not a shape: change the hole and every copy follows. Select a round "
             "edge too to turn the copies about it.",
         where="model/Modify/Pattern"),
    Step("Mirror it",
         "Click a hole's rim again, then Modify → <b>Mirror step</b>. It mirrors across the middle of the "
         "part; pick the plane in Across, and ✓.",
         lambda w, s: _new_steps(w, s, "pattern", lambda f: f.pattern and f.pattern.get("type") == "mirror"),
         _count,
         where="model/Modify/Mirror step"),
    Step("Thread one",
         "Click a hole's rim (or its wall), then Modify → <b>Thread</b>. It picks the size that fits the "
         "hole; ✓.",
         lambda w, s: _new_steps(w, s, "thread"),
         _count,
         tip="Threads are modelled, so they print and show on drawings. A rod's outside takes a thread "
             "the same way.",
         where="model/Modify/Thread"),
], outro="Hole, Pattern and Mirror step work on cuts and bosses too: select a face the step made.")

SHAPING = Tutorial("shape", "Shaping a body directly",
                   "Change a part by its faces and edges: push and pull, round and bevel, tilt and hollow.", [
    Step("Push or pull a face",
         "Drag the top face up or down, or click it and Modify → <b>Push/Pull</b>. Type <b>5</b> and Enter.",
         lambda w, s: _new_steps(w, s, "pushpull"),
         _count,
         tip="Pulling out adds, pushing in cuts. Any flat face moves this way, and the faces round it follow.",
         where="model/Modify/Push/Pull"),
    Step("Round an edge",
         "Click an upright edge, then Modify → <b>Fillet</b>. Type <b>6</b> and ✓.",
         lambda w, s: _new_steps(w, s, "fillet"),
         _count,
         tip="Ctrl+click several edges to round them together. Dragging the rounded edge later resizes it.",
         where="model/Modify/Fillet"),
    Step("Bevel an edge",
         "Click a top edge, then Modify → <b>Chamfer</b>. Type <b>2</b> and ✓.",
         lambda w, s: _new_steps(w, s, "chamfer"),
         _count,
         where="model/Modify/Chamfer"),
    Step("Tilt a face",
         "Click a side face, then Modify → <b>Tilt face</b>. Type <b>5</b> (degrees) and ✓.",
         lambda w, s: _new_steps(w, s, "tilt_face"),
         _count,
         tip="Tilting gives a moulded part its draft. Select one of the face's edges too to choose what it "
             "turns about.",
         where="model/Modify/Tilt face"),
    Step("Hollow it out",
         "Click the bottom face (orbit to see it), then Modify → <b>Shell</b>. Set the wall to <b>2</b> "
         "and ✓.",
         lambda w, s: _new_steps(w, s, "shell"),
         _count,
         tip="A shell keeps the outside and the fillets; the faces you pick are left open.",
         where="model/Modify/Shell"),
], outro="Every one of these is a step in the History: drag a step to reorder it, or the rollback bar to "
         "work earlier on.")

VARIABLES = Tutorial("variables", "Variables and variants",
                     "Size a part with named values, change one to resize everything, and keep sets of "
                     "them as variants (small, large).", [
    Step("Add a variable",
         "Click <b>Variables</b> at the top right (Ctrl+Shift+V), type <b>width</b> as the Variable and "
         "<b>60</b> as the Value, click <b>Add</b>, then OK.",
         lambda w, s: bool(w.doc.variables),
         tip="A variable is a number with a name, in millimetres (or degrees). Formulas work: "
             "<code>height = width / 2</code>."),
    Step("Size the sketch with it",
         "Double-click the <b>Outline</b> sketch in the History. Double-click the <b>60</b> dimension and "
         "type <b>width</b>, then Enter.",
         lambda w, s: (sk := _sketch(w)) is not None and any(
             c.expression and any(n in c.expression for n in w.doc.variables) for c in sk.constraints),
         tip="The dimension keeps the formula (<code>width = 60 mm</code> shows on the sketch); typing a "
             "plain number later drops it."),
    Step("Leave the sketch",
         "Click <b>✓ Exit sketch</b>.",
         lambda w, s: w.mode == "model",
         where="sketch//Exit sketch"),
    Step("Change it",
         "Open Variables again, type <b>width</b> and <b>90</b>, Add (it replaces the old value) and OK. The "
         "block follows.",
         lambda w, s: _quiet(w) and w.doc.variables != s,
         _variables,
         tip="View → Variable tags shows each variable on the model: click a tag to type a value, or drag "
             "it."),
    Step("Keep two variants",
         "Click <b>Variants</b> beside Variables and <b>＋ Add</b> one (this size), then change width and "
         "add another.",
         lambda w, s: len(w.doc.variants) >= 2,
         tip="The Variant list switches between them, and the model rebuilds at each one's sizes: one part, "
             "M6 / M8 / M10."),
], outro="Every number field takes a variable: extrude lengths, fillets, patterns, holes.")

ASSEMBLY = Tutorial("assembly", "Assemblies: mates and joints",
                    "Fit a pin into a plate's hole, hinge it so it turns, drive it, and spread the parts out "
                    "to see how they go together.", [
    Step("Make an axis",
         "Click the rim of the hole in the plate (its round top edge), then Construct → <b>Axis</b>, and ✓.",
         lambda w, s: _new_steps(w, s, "axis"),
         _count,
         tip="A construction axis is something to turn about: a hinge, a circular pattern, a revolve.",
         where="model/Construct/Axis"),
    Step("Put the pin in the hole",
         "Click the pin's round side, Ctrl+click the hole's rim, then Assemble → <b>Mate</b>. The pin "
         "lines up with the hole; slide it with <b>Along</b>, and ✓.",
         lambda w, s: _new_steps(w, s, "joint", lambda f: (f.joint or {}).get("type") == "mate"),
         _count,
         tip="Two flat faces mate face to face (or flush) instead. The smaller body is the one that moves.",
         where="model/Assemble/Mate"),
    Step("Hinge it",
         "Double-click the pin to select it, then Assemble → <b>Joint</b>. Pick <b>Hinge</b> on the axis, "
         "and ✓.",
         lambda w, s: _new_steps(w, s, "joint", lambda f: (f.joint or {}).get("type") not in (None, "mate")),
         _count,
         tip="A joint says how a body may move: a hinge turns, a slider slides, a cylindrical joint does both. "
             "Limits stop it.",
         where="model/Assemble/Joint"),
    Step("Drive it",
         "Assemble → <b>Drive</b>: drag the slider to turn the pin, or ▶ Play. ✓ leaves it where it is.",
         _seen("drive"),
         tip="With Overlaps checked, it says where bodies run into each other as it moves.",
         where="model/Assemble/Drive"),
    Step("Explode it",
         "Assemble → <b>Explode</b>: the parts spread apart. Set Spread and ✓.",
         lambda w, s: w.doc.exploded > 0 and _quiet(w),
         tip="Exploding is only for looking: the model doesn't change, and Esc puts it back together. A "
             "drawing sheet can show it exploded.",
         where="model/Assemble/Explode"),
], outro="Assemble → Component… brings in other rCad projects and STEP files as parts; Inspect → "
         "Interference finds bodies that overlap.")

SHEET = Tutorial("sheet", "Sheet metal",
                 "Make a bracket from a flat plate: bend flanges on its edges and save the flat pattern for "
                 "cutting.", [
    Step("Make the plate",
         "Create → <b>Sheet metal</b> turns the sketch into a plate. Set Thickness <b>2</b> and ✓.",
         lambda w, s: _new_steps(w, s, "sheet"),
         _count,
         tip="Bend radius and K-factor say how it bends (0.44 suits steel); the flat pattern uses them.",
         where="model/Create/Sheet metal"),
    Step("Bend a flange",
         "Click one of the plate's long top edges, then Create → <b>Flange</b>. Set the Length <b>20</b> "
         "and ✓.",
         lambda w, s: _quiet(w) and any(f.kind == "sheet" and len((f.sheet or {}).get("flanges", [])) >= 1
                                        for f in w.doc.features),
         tip="Up or Down picks which way it bends; Angle 90° is square.",
         where="model/Create/Flange"),
    Step("Bend part of an edge",
         "Click the opposite edge, Flange again, and set <b>In from one end</b> and <b>and the other</b> "
         "to <b>15</b>: it stops short of the corners, with bend reliefs cut for it. ✓.",
         lambda w, s: _quiet(w) and any(
             f.kind == "sheet" and any(fl.get("from") or fl.get("to") for fl in (f.sheet or {}).get("flanges", []))
             for f in w.doc.features),
         where="model/Create/Flange"),
    Step("Save the flat pattern",
         "Create → <b>Flat pattern…</b> and pick a name: the part unfolded, as DXF for a laser or "
         "punch.",
         _seen("flat_pattern"),
         tip="A 2D drawing (File → 2D drawing) can show the flat pattern too, with the bend lines.",
         where="model/Create/Flat pattern…"),
], outro="Flanges can take side tabs, and edit again by double-clicking the Sheet metal step.")

PARTS = Tutorial("parts", "Standard parts",
                 "Put screws, washers and nuts in the holes of a part, sized to fit, then check the weight "
                 "and that nothing overlaps.", [
    Step("A screw in a hole",
         "Click the round top edge of one hole, then Create → <b>Standard part…</b>. It picks a screw that fits the "
         "hole; choose the kind and OK. It sits in the hole: ✓ keeps it there.",
         lambda w, s: _new_steps(w, s, "component", lambda f: (f.imported or {}).get("format") == "library"),
         _count,
         tip="ISO hex and socket screws, nuts, washers, dowel pins and bearings, metric or inch. Tick "
             "Threads to model them.",
         where="model/Create/Standard part…"),
    Step("Bolt every hole",
         "Click another hole's top edge, open Standard part… again and tick <b>Into every hole like it</b>, "
         "<b>A washer under the head</b> and <b>A nut on the far side</b>. OK: they all go in at once.",
         lambda w, s: _new_steps(w, s, "component", lambda f: bool(((f.imported or {}).get("library") or {})
                                                                    .get("also"))),
         _count,
         tip="The screw is made long enough for the washers and the nut, and the whole stack is one undo "
             "step.",
         where="model/Create/Standard part…"),
    Step("Weigh it",
         "Inspect → <b>Mass</b>: each body's mass from its material, and the centre of gravity.",
         _seen("mass"),
         tip="Give a body a material (its ⋯ → Material…) and its density follows.",
         where="model/Inspect/Mass"),
    Step("Check for overlaps",
         "Inspect → <b>Interference</b>: which bodies run into each other, and by how much.",
         _seen("interference"),
         where="model/Inspect/Interference"),
], outro="Standard parts are components: their Size and Length can be changed by double-clicking them.")

INSPECT = Tutorial("inspect", "Inspect and share",
                   "Measure, look inside with a section, check the walls for printing, then make a 2D "
                   "drawing and export the model.", [
    Step("Measure",
         "Click the top face and Ctrl+click the bottom one (orbit to see it): the tag at the top of the "
         "view gives the distance between them.",
         lambda w, s: len(w.view.sel_faces) + len(w.view.sel_edges) >= 2,
         tip="An edge gives its length (Ø if round), a face its area, a body (double-click) its volume."),
    Step("Look inside",
         "View → <b>Section</b> cuts the model open on screen. Drag the arrow or set At, then ✓.",
         _seen("section"),
         tip="Only the view is cut: the model doesn't change. Section again changes it, ✕ or Esc ends it.",
         where="model/View/Section"),
    Step("Check the walls",
         "Inspect → <b>Wall thickness</b>: faces red where the wall is thinner than you set. ✓ or ✕ ends it.",
         _seen("thickness"),
         tip="Draft and Overhang analysis (beside it) check a part for moulding and 3D printing.",
         where="model/Inspect/Wall thickness…"),
    Step("Make a drawing",
         "File → <b>2D drawing…</b> (Ctrl+D): front, top, side and 3D views on a sheet, with sizes. Close "
         "it when you've looked.",
         _seen("drawing"),
         tip="It saves as PDF, SVG or DXF, and the sheet is kept with the project."),
    Step("Export it",
         "File → <b>Export…</b> and pick a name: STEP for other CAD programs, STL or 3MF to 3D print.",
         _seen("export"),
         tip="Bodies are kept apart, in their colours (3MF)."),
], outro="View → Save image… makes a picture of the view, for a quick look.")

SCRIPT = Tutorial("script", "Script steps",
                  "Make a shape with a few lines of Python (build123d) as a step of the history, sized by a "
                  "variable.", [
    Step("Write a script step",
         "Create → <b>Script step…</b> opens with an example that makes a box. Press <b>OK</b> to run it.",
         lambda w, s: _new_steps(w, s, "script"),
         _count,
         tip="Set <code>result</code> to a shape; <code>bd</code> is build123d and <code>part</code> the "
             "model so far. New body, Add or Cut says what it does with it.",
         where="model/Create/Script step…"),
    Step("Size it by a variable",
         "Add a variable <b>size</b> = <b>20</b> (Variables, top right). Double-click the script step and "
         "use <code>size</code> in it, say <code>bd.Box(size, size, size)</code>. OK.",
         lambda w, s: _quiet(w) and any(f.kind == "script" and f.script and any(
             n in f.script.get("code", "") for n in w.doc.variables) for f in w.doc.features),
         tip="It runs again whenever the model rebuilds, so changing size changes the shape. Projects "
             "with scripts ask before running them."),
], outro="A script step can make anything build123d can: gears, lattices, text on a curve.")

TUTORIALS = [FIRST, SKETCHING, REVOLVE, HOLES, SHAPING, VARIABLES, ASSEMBLY, SHEET, PARTS, INSPECT, SCRIPT]
BY_KEY = {t.key: t for t in TUTORIALS}
SETUPS = {"revolve": None, "sketch": None, "holes": _block, "shape": _block, "variables": _sketched_block,
          "assembly": lambda w: _block(w, (60.0, 40.0, 10.0), holes=[(20.0, 20.0, 5.0)], pin=(90.0, 20.0, 4.9, 30.0)),
          "sheet": _rectangle_sketch,
          "parts": lambda w: _block(w, (80.0, 50.0, 10.0), holes=[(15.0, 15.0, 3.2), (65.0, 15.0, 3.2),
                                                                   (15.0, 35.0, 3.2), (65.0, 35.0, 3.2)]),
          "inspect": lambda w: _block(w, holes=[(40.0, 25.0, 8.0)]),
          "script": _block}
for _t in TUTORIALS:
    _t.setup = SETUPS.get(_t.key)
STEPS = FIRST.steps  # (the first part's, as before)


# -- finished tutorials, kept between runs
def _settings() -> QSettings:
    return QSettings("rcad", "rcad")


def finished() -> set[str]:
    try:
        keys = json.loads(str(_settings().value("tutorials_done", "[]")))
    except (TypeError, ValueError):
        return set()
    return {str(k) for k in keys} if isinstance(keys, list) else set()


def mark_finished(key: str):
    _settings().setValue("tutorials_done", json.dumps(sorted(finished() | {key})))


def next_after(key: str) -> Tutorial | None:
    """The next tutorial in the list not done yet (after `key`, round to the start)."""
    done = finished() | {key}
    k = next((i for i, t in enumerate(TUTORIALS) if t.key == key), -1)
    order = TUTORIALS[k + 1:] + TUTORIALS[:k + 1]
    return next((t for t in order if t.key not in done), None)


class TutorialPicker(QDialog):
    """Tools → 🎓 Tutorials…: the list, each with what it covers and a ✓ once done."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Tutorials")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Each tutorial starts a new project of its own and walks through one part of "
                             "rCad, step by step.", self))
        self.list = QListWidget(self)
        self.list.setWordWrap(True)
        self.list.setSpacing(2)
        self.list.itemDoubleClicked.connect(lambda _i: self._start())
        lay.addWidget(self.list, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        self.start_button = buttons.addButton("Start", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self._start)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.fill()
        self.resize(520, 560)

    def fill(self):
        done = finished()
        self.list.clear()
        for k, t in enumerate(TUTORIALS):
            mark = "✓ " if t.key in done else ""
            item = QListWidgetItem(f"{mark}{k + 1}. {t.title}  ·  {len(t.steps)} steps\n{t.blurb}")
            item.setData(Qt.UserRole, t.key)
            item.setToolTip(t.blurb)
            self.list.addItem(item)
        first = next((i for i, t in enumerate(TUTORIALS) if t.key not in done), 0)
        self.list.setCurrentRow(first)

    def _start(self):
        item = self.list.currentItem()
        if item is not None:
            self.accept()
            self.owner.start_tutorial(item.data(Qt.UserRole))


class TutorialCard(QFrame):
    """The card over the view. Owner: the main window (its state is checked each CHECK_MS)."""

    def __init__(self, parent: QWidget, owner):
        super().__init__(parent)
        self.owner = owner
        self.setObjectName("tutorialCard")
        self.setStyleSheet(
            "#tutorialCard { background: rgba(28,30,36,235); border: 1px solid rgba(255,255,255,50);"
            "  border-radius: 10px; }"
            "#tutorialCard QLabel { color: #e8e8ec; }"
            "#tutorialCard QLabel#count { color: #9aa0b0; font-size: 11px; }"
            "#tutorialCard QLabel#title { font-weight: bold; font-size: 14px; }"
            "#tutorialCard QLabel#tip { color: #aeb4c2; font-size: 11px; }"
            "#tutorialCard QLabel#tick { color: #6fdc8c; font-weight: bold; }"
            "#tutorialCard QPushButton { color: #ffffff; background: rgba(255,255,255,30);"
            "  border: 1px solid rgba(255,255,255,60); border-radius: 4px; padding: 3px 10px; }"
            "#tutorialCard QPushButton:hover { background: rgba(70,110,200,230); }"
            "#tutorialCard QToolButton { color: #ffffff; border: none; padding: 0 4px; }")
        self.setFixedWidth(360)
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 10, 12)
        top = QHBoxLayout()
        self.count = QLabel(self)
        self.count.setObjectName("count")
        self.all = QToolButton(self)
        self.all.setText("All tutorials")
        self.all.setToolTip("The list of tutorials")
        self.all.clicked.connect(owner.open_tutorials)
        close = QToolButton(self)
        close.setText("✕")
        close.setToolTip("Stop the tutorial")
        close.clicked.connect(owner.stop_tutorial)
        top.addWidget(self.count)
        top.addStretch(1)
        top.addWidget(self.all)
        top.addWidget(close)
        box.addLayout(top)
        self.title = QLabel(self)
        self.title.setObjectName("title")
        box.addWidget(self.title)
        self.text = QLabel(self)
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.RichText)
        box.addWidget(self.text)
        self.tip = QLabel(self)
        self.tip.setObjectName("tip")
        self.tip.setWordWrap(True)
        self.tip.setTextFormat(Qt.RichText)
        box.addWidget(self.tip)
        self.tick = QLabel("✓ Done", self)
        self.tick.setObjectName("tick")
        box.addWidget(self.tick)
        row = QHBoxLayout()
        self.back = QPushButton("◀ Back", self)
        self.back.clicked.connect(lambda: owner.tutorial_go(owner.tutorial_step - 1))
        self.next = QPushButton("Skip ▶", self)
        self.next.clicked.connect(lambda: owner.tutorial_go(owner.tutorial_step + 1))
        self.then = QPushButton(self)
        self.then.clicked.connect(self._then)
        self.then.hide()
        box.addWidget(self.then)  # (a row of its own: the next tutorial's name is long)
        row.addWidget(self.back)
        row.addStretch(1)
        row.addWidget(self.next)
        box.addLayout(row)
        self._then_key: str | None = None
        self.hide()

    def _then(self):
        if self._then_key:
            self.owner.start_tutorial(self._then_key)

    def show_step(self, k: int, done: bool):
        t = self.owner.tutorial
        steps = t.steps
        if k >= len(steps):
            self.count.setText(t.title)
            self.title.setText("Well done")
            self.text.setText(t.outro or "That's the end of this tutorial.")
            self.tip.hide()
            self.tick.hide()
            self.back.show()
            self.next.setText("Close")
            after = next_after(t.key)
            self._then_key = after.key if after else None
            self.then.setText(f"Next: {after.title} ▶" if after else "")
            self.then.setVisible(after is not None)
        else:
            s = steps[k]
            self.count.setText(f"{t.title} · step {k + 1} of {len(steps)}")
            self.title.setText(s.title)
            self.text.setText(s.text)
            self.tip.setText(s.tip)
            self.tip.setVisible(bool(s.tip))
            self.tick.setVisible(done)
            self.back.setVisible(k > 0)
            self.then.hide()
            self.next.setText("Next ▶" if done else "Skip ▶")
        self.adjustSize()
        self.move(12, 12)
        self.show()
        self.raise_()


class TutorialMixin:
    """Mixed into MainWindow."""

    def _init_tutorial(self):
        self.tutorial = FIRST
        self.tutorial_step = -1  # -1: not running
        self._tutorial_start = None
        self._tutorial_done = False
        self._tutorial_seen: set[str] = set()
        self._tutorial_hinted = False
        self.tutorial_card = TutorialCard(self.view, self)
        self.tutorial_picker: TutorialPicker | None = None
        self._tutorial_timer = QTimer(self)
        self._tutorial_timer.setInterval(CHECK_MS)
        self._tutorial_timer.timeout.connect(self.check_tutorial)
        self._tutorial_advance = QTimer(self)
        self._tutorial_advance.setSingleShot(True)
        self._tutorial_advance.setInterval(ADVANCE_MS)
        self._tutorial_advance.timeout.connect(lambda: self.tutorial_go(self.tutorial_step + 1))

    @property
    def tutorial_running(self) -> bool:
        return self.tutorial_step >= 0

    def open_tutorials(self) -> TutorialPicker:
        """Tools → 🎓 Tutorials…: the list to pick from."""
        if self.tutorial_picker is None:
            self.tutorial_picker = TutorialPicker(self)
        self.tutorial_picker.fill()
        self.tutorial_picker.show()
        self.tutorial_picker.raise_()
        return self.tutorial_picker

    def start_tutorial(self, key: str = "first") -> bool:
        """Start a tutorial over in a new project (asking first if there are unsaved changes)."""
        if not self._confirm_discard():
            return False
        self.dirty = False  # (already asked)
        self._settle_session()
        t = BY_KEY.get(key, FIRST)
        self.tutorial = t
        if t.setup is None:
            self.file_new()
        else:
            t.setup(self)
        self._tutorial_seen = set()
        self.tutorial_go(0)
        self._tutorial_timer.start()
        return True

    def stop_tutorial(self):
        self.tutorial_step = -1
        self._tutorial_timer.stop()
        self._tutorial_advance.stop()
        self.tutorial_card.hide()
        self.ribbon.hint(None)
        self.view.setFocus()

    def tutorial_note(self, name: str):
        """A tool that only shows something was opened (see the module's docstring)."""
        if self.tutorial_running:
            self._tutorial_seen.add(name)

    def tutorial_go(self, k: int):
        steps = self.tutorial.steps
        if k >= len(steps) + 1 or k < 0:
            self.stop_tutorial()
            return
        self._tutorial_advance.stop()
        self.tutorial_step = k
        self._tutorial_done = False
        self._tutorial_hinted = False
        self._tutorial_start = steps[k].begin(self) if k < len(steps) else None
        if k >= len(steps):
            mark_finished(self.tutorial.key)
            self.ribbon.hint(None)
        self.tutorial_card.show_step(k, False)
        self.view.setFocus()
        self.check_tutorial()

    def _hint_step(self):
        """Light up the ribbon button the step names (once its page is showing; its tab opened once)."""
        steps = self.tutorial.steps
        k = self.tutorial_step
        where = steps[k].where if 0 <= k < len(steps) else ""
        if not where:
            self.ribbon.hint(None)
            return
        page, tab, name = where.split("/", 2)
        if self.ribbon.page != page:
            self.ribbon.hint(None)
            self._tutorial_hinted = False
            return
        if not self._tutorial_hinted:
            self._tutorial_hinted = True
            if tab:
                self.ribbon.show_tab(tab)
        self.ribbon.hint((page, tab, name))

    def check_tutorial(self) -> bool:
        """Is the current step done? (It then shows ✓ and moves on shortly.)"""
        k = self.tutorial_step
        steps = self.tutorial.steps
        if not 0 <= k < len(steps) or self._tutorial_done:
            return self._tutorial_done
        self._hint_step()
        try:
            done = bool(steps[k].done(self, self._tutorial_start))
        except Exception:
            done = False
        if done:
            self._tutorial_done = True
            self.tutorial_card.show_step(k, True)
            self._tutorial_advance.start()
        return done
