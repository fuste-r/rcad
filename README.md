# rCad

A small parametric 3D CAD app for Linux, built on [build123d](https://github.com/gumyr/build123d) (OpenCascade), [SolveSpace](https://solvespace.com/)'s `libslvs` constraint solver, and PySide6.

- Sketch on the XY/XZ/YZ planes or on any planar face (line, rectangle, circle, arc), with construction geometry for reference
- Curves split each other where they cross: overlapping shapes and lines drawn across a shape make separate regions, each of which can be picked, extruded, or revolved on its own
- Geometric and dimensional constraints solved by libslvs
- Extrude, revolve, sweep, and loft (add or cut), face push/pull, fillet, chamfer, shell (hollow a body, leaving picked faces open), thicken (flat or curved faces), offset faces (their neighbours follow), ISO threads (rods and tapped holes), patterns (repeat a hole, cut or boss in a row, a grid or around an axis), mirrored steps (a hole, cut or boss mirrored across a world or construction plane), screw holes (ISO M2 to M12: plain, counterbore or countersink, through or to a depth, placed by their distances from the face's edges), construction planes and axes that follow the faces and edges they were made from
- Feature history that rebuilds on edit (a step that fails is shown in red with the reason and skipped, so the steps after it still apply; hovering a step outlines the faces and edges it made, and draws what it is built from green and dashed on top (the faces, edges, corners or bodies picked for it, its sketch, its construction plane or axis, the step a pattern repeats; a fillet's original sharp edge shows though it is gone); unchecking a step switches it off, it is marked (off), and the steps built from it fail and say so; drag steps to reorder them (a step dropped inside a folder joins it), F2 to rename; select steps and press Ctrl+G to group them into a named folder that folds (double-click it), switches all its steps off with one check box, moves them together when dragged or with Ctrl+Up/Down, and shows how many of them failed; drag the rollback bar up to see the model at an earlier step and add steps there; rebuilds run in a background process, so the view can still be turned, and a slow one can be stopped with Stop or Esc, undoing the change that started it); save/load `.rcad` projects (JSON); import STEP solids (kept in the project, as a step in the history); export STEP, STL, and 3MF (each body its own object, named Body N, in its colour, in millimetres, ready for a slicer); export a sketch as DXF (right-click it in the history → Export as DXF…: true lines, circles and arcs in the sketch's own coordinates, in millimetres, construction geometry on a dashed layer of its own)

## Install

Python 3.10+ is required.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`py-slvs` ships no wheels for recent Python versions, so `pip` builds it from source and needs SWIG. If that fails:

```sh
pip install swig scikit-build cmake ninja setuptools wheel
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --no-build-isolation py-slvs
pip install -e ".[dev]"
```

## Run

```sh
rcad            # or: python -m rcad
```

On Wayland with NVIDIA, if the OpenGL context fails to create, try `QT_QPA_PLATFORM=xcb rcad`.

## Controls

| Action | Input |
| --- | --- |
| Orbit (3D view) | left or right drag |
| Pan | middle drag, or Shift + left drag |
| Zoom | mouse wheel |
| Standard view (Top, Bottom, Front, Back, Left, Right) | click a face of the cube in the top-right corner; drag the cube to orbit |
| Reference planes | the Top (XY), Front (XZ), and Right (YZ) planes through the origin highlight under the pointer; click one (where no part of the model is in the way) and use ✏️ Sketch to sketch on it. P hides or shows them |
| Multi-select | Ctrl + click |
| Whole body / whole outline | double-click a face or edge (a sketch line selects every line connected to it); Ctrl adds |
| Move or mirror a body | select it (double-click), then ✥ Move (X/Y/Z offsets, a rotation about X, Y or Z through its centre) or ⇋ Mirror (across the YZ, XZ or XY plane at an offset, or across a flat face: Ctrl+click it to add it to the selection); Keep: Move/Copy. A moved or mirrored body joins the bodies it ends up touching or overlapping |
| Split a body | select it (double-click), then Modify → ⫽ Split body (or ⋯ → ⫽ Split): it is cut in two along the XY, XZ or YZ plane (starting through the body's middle; type or drag where), a construction plane (the one selected, if any), or a flat face Ctrl+clicked into the selection, which the split then follows. Keep: Both (two separate bodies, each with its own colour and see-through), Above or Below the plane. The halves stay apart through later steps, unless something added touches both |
| Combine bodies | select two or more bodies (double-click one, Ctrl+double-click the others), then ∪ Union, − Subtract or ∩ Intersect beside them (or Modify → ⊕ Combine bodies). Subtract takes the others away from the largest body at first; From picks another. Keep: Use up, or Keep the tools (subtract) or all the originals (intersect). To have bodies to combine, extrude or revolve with Operation → New body: it stays a body of its own even where it overlaps others |
| Colour, see-through, isolate | select a body (double-click), then ⋯ (or right-click): 🎨 Colour… gives it a colour, ◐ See-through lets you see and work on what's behind it, ↺ Default look puts it back. Colours are saved with the project, can be undone, and stay on the body as the history changes it. ◎ Isolate shows only the selected bodies (the others can't be picked either) until ◎ Show all, or Esc with nothing selected |
| Select everything | Ctrl + A (every body, or everything in the sketch) |
| Measure | select it: the tag at the top of the view adds the measurements. An edge: length, or Ø if round; a face: area (and Ø if a cylinder); two faces or edges: the distance between them (the gap if parallel; centres apart for two round edges) and the angle; a body (double-click): volume, area and size; several faces or edges: total area or length; a corner: its X, Y, Z; two corners: the distance and ΔX ΔY ΔZ; a corner and a face or edge: the distance. In the display units |
| Section view | ◧ Section on the tool line cuts the model open on screen: along the selected plane or flat face, else XY (or XZ, YZ) through the model's middle. In the settings bar, At moves the cut (or drag the arrow on the plane), Flip shows the other side; the cut faces are filled and hatched in each body's colour. ✓ keeps it on while you work (picking goes through what is cut away); ◧ Section again changes it, and ✕ or Esc with nothing selected turns it off. Display only: the history and exports don't change |
| Keyboard shortcuts | ? or F1 (or ⌨ Keys on the tool line) lists them for the mode you're in. Model: S sketch, E extrude, R revolve, U push/pull, H hole, F fillet, C chamfer, M move, Shift+M mirror, Shift+P pattern, W plane, Shift+W axis, Home fit. Sketch: S select, L line, R rectangle, C circle, A arc, Shift+A tangent arc, T trim, J project, Y polygon, G fillet, O offset, M move, Shift+P pattern, D dimension (two lines: their angle or gap), H/V horizontal/vertical, Q construction, E extrude. A letter goes into an open value box only if it can begin a value (a digit, or a variable's first letter) |
| Import a part | 📥 (Ctrl+I) and pick a STEP file: its solid bodies are added as a step (in mm, whatever units the file uses) and kept in the project, so the file isn't needed afterwards. Drill, fillet, push/pull, measure or pattern on them like any other body; Move body places them |
| Pick corners | click near a model corner (a dot shows when the pointer is close); Ctrl+click adds more. Three corners → ▱ Plane through them; two → ⟋ Axis through them |
| Box select | in the model Ctrl + drag (adds the visible edges wholly inside); in a sketch drag from empty space (points, lines and circles wholly inside; Ctrl adds) |
| Cancel / clear selection | Esc (a tag at the top of the view names what is selected) |
| Step back | right-click (without dragging): cancels an open tool, then drops a half-drawn shape, then leaves the drawing tool, then leaves the sketch. On something (or with something selected) it opens that selection's tools at the pointer instead |
| Next step for a selection | use the quick buttons beside it: a face offers Sketch and Push/Pull, edges Fillet and Chamfer (and 🗑 for a fillet's edge), a highlighted region Extrude and Revolve, sketch geometry the constraints that fit it; ⋯ holds the rest |
| Push/pull a face | select it, then drag it |
| Drill a hole | click a flat face where the hole goes, then ⋯ → ⊚ Hole; pick the size and type in the settings bar |
| Hollow a body | select the faces to leave open (Ctrl+click for more), then ⋯ → ◫ Shell; set the wall thickness and whether walls go inside or outside |
| Offset faces | select faces, flat or curved (Ctrl+click for more), then ⋯ → ⇱ Offset (or Modify → ⇱ Offset face); type a distance, + out of the body and − into it. The faces around them stretch or shrink to follow (lift a chamfered top and the chamfers grow with it; offset a hole's wall to make the hole bigger or smaller), and faces that run smoothly into a picked one, like a fillet's chain, move with it |
| Delete faces | select faces (Ctrl+click for more: all of a fillet's, a hole's wall, a boss's sides and top), then ⋯ → ⌫ Delete face (or Modify → ⌫ Delete face) and ✓: they are removed and the faces around them extend until they meet, as if that detail had never been made. Handy on imported STEP parts, which have no steps to edit. When the neighbours can't close the gap (a box's top), the step says so |
| Threads | select a round face (a rod's outside or a hole's wall), then ⋯ → 🔩 Thread (or Modify → 🔩 Thread): a modelled ISO metric coarse thread (M1.6 to M24), sized to fit (a rod by its diameter, a hole as a tap drill). Set the size, the length (all of the face, or part of it from its free end), Right- or Left-hand, and Lead-in (a 45° bevel where the thread starts at a free end). The thread runs out past free ends and stops short of a shoulder or a blind hole's bottom; it follows its face when earlier steps change |
| Repeat a hole, cut or boss | select a face it made (e.g. the hole's wall), then ⋯ → ▦ Pattern; also select a round edge to turn copies about its axis |
| Mirror a hole, cut or boss | select a face it made, then ⋯ → ⇋ Mirror (or right-click its step → Mirror this step…); it starts across the world plane through the part's middle. With a construction plane selected in the view, Mirror this step… uses that plane |
| Mirror or turn bodies about construction geometry | the body Mirror's Plane choice lists the plane steps; Move's About choice lists the axis steps |
| Add a construction plane | Construct → ▱ Plane with: a plane or flat face selected (offset), two flat faces (midway, or halving the angle where they meet), or a straight edge (turned about it, from the face selected with it or the world plane it lies in) |
| Add a construction axis | Construct → ⟋ Axis with: a round edge or face, a straight edge, two flat faces that meet, or two round edges (through their centres) |
| Sketch on a construction plane | click the plane, then ✏️ Sketch (or right-click its step → Sketch on this plane); the sketch moves with the plane |
| Pattern or revolve about an axis step | pick the axis step in the pattern's Along / Axis choice, or the revolve's Axis choice |
| Extrude a sketch region | click it (an arrow appears on it), then drag the region or the arrow; type a size while dragging as with push/pull. While regions are picked, a plain click on another region of the same sketch adds it and clicking a picked one drops it. The result adds or cuts depending on where it goes |
| Taper an extrusion | in the Extrude settings bar, set **Taper** to an angle: the sides lean in toward the far end (out when negative), and holes in the profile widen so every wall drafts the same way. A taper so steep that the sides meet before the far end fails on the step and says so |
| Fillet or chamfer an edge | drag the edge across itself: toward the body (push) rounds it, away from the body (pull) bevels it; you can switch direction mid-drag. Dragging a fillet's rounded edge resizes it, and pulling it turns it into a chamfer. If the body side can't be seen (the edge faces you), dragging up the screen counts as a pull |
| Exact size while dragging a face or edge | type a value (units, maths and variables work: `2in + 5mm`, `wall * 2`), then Enter or click; Esc cancels |
| Change the size just made | click the value box left on the model and type, or drag it sideways to scrub (Shift: fine, Ctrl: coarse) |
| Change a sketch dimension | click its label on the sketch (hovering shows what it measures in red): the settings bar opens with its value and the sketch follows as you type or drag the value sideways; Enter keeps it, Esc puts it back. Right-click the label to delete the dimension. Double-clicking it in the Constraints list does the same |
| Constraint marks | each constraint without a dimension shows a small faint symbol beside what it holds (H/V horizontal and vertical, ∥ parallel, ⊥ perpendicular, = equal, ● coincident, ∈ on a line/circle/arc, M midpoint, T tangent, ⇋ symmetry, Fix). Hover one to see its geometry, click to select it, then Delete (or right-click it) to remove it. Constrain ▾ → Show constraint marks hides them; while a drawing tool is active they let clicks through |
| Refused constraints | a constraint that contradicts or repeats others, or that would shrink a line, circle or arc to nothing, is not added: the status bar says why and the constraints it clashes with turn red for a few seconds |
| Draw an arc | ◠ Arc: click the centre, then the start (this sets the radius), then move round either way and click where it ends. Type R for the radius before the start, ∠ for the angle it sweeps (negative: clockwise) before the end. Tangent, Radius and Concentric are in Constrain; a line and an arc (or two arcs) can be tangent where they share an end |
| Tangent arc | ◡ Tangent arc: click the end of a line or arc and the arc leaves it smoothly, bending toward the pointer; click where it ends (R and ∠ can be typed). It goes on from its end until Esc. Choosing Tangent arc or Line in the middle of a chain carries on from the chain's end, and a line drawn on from an arc's end snaps straight along its tangent. Every joint drawn this way is held tangent |
| Polygon | ⬡ Polygon (Y): click the centre, then a corner. Type Sides (3 to 64; the last number used is kept) and Ø across the corners. Its corners sit on a dashed construction circle and its sides are held equal, so it stays regular when dragged or dimensioned; dimension the circle to size it |
| Round a corner | ◜ Fillet (G): select a corner (or the two lines meeting there) and press G, or pick the tool and click corners. Both lines are cut back and a tangent arc joins them, with its radius open in the settings bar to type or drag (it starts at the last radius used, or half the most that fits). The radius stays a dimension; one too big for the lines is refused. A corner that is dimensioned or held stays, as a point where the lines would meet |
| Angle between two lines | select two lines and press D (or Constrain → Angle): type or drag the angle in the settings bar. Lines that meet are measured at the corner you see; parallel lines get their gap instead |
| Equal radius | select two or more circles or arcs (a fillet's arc too) and pick Equal radius from the quick buttons or Constrain; they all take the first one's size |
| Dimensions that follow variables | type a variable into any dimension (`wall*2` for a Ø, `a/2` for an angle): the dimension keeps the formula, shows it on the sketch (`Ø wall*2 = 10 mm`), and changes when the variable does. Typing a plain number drops the formula |
| Trim | ✂ Trim: point at a line, circle or arc and the piece between the nearest crossings (or out to a free end) shows red; click to remove it, or drag across several pieces to remove them all in one step. A line can split in two (the halves stay in line), a circle becomes an arc (its diameter becomes a radius), and new ends stay on the curve that cut them. Constraints that no longer apply, such as a midpoint or equal length, are removed and named in the status bar |
| Offset | select lines, arcs or circles (double-click picks a whole outline), then Modify ▾ → ⧉ Offset (or ⋯ on the quick buttons): type or scrub the distance and pick the side (Outside/Inside for an outline, Left/Right for an open chain) in the settings bar; the copy previews as you go. Lines stay parallel at that distance and corners meet (or are rounded where they can't), arcs keep their centre, and the one dimension shown edits the whole offset. An offset circle keeps its centre but not its radius link |
| Move, turn or scale | select sketch items and press M (or Modify → ✥ Move / rotate / scale): type or drag ΔX, ΔY, Angle and Scale (`150%` works) in the settings bar; turning and scaling go about the selection's middle. Dimensions on what is scaled scale with it, horizontal/vertical marks swap on a quarter turn and are removed on other turns, and a move that constraints to the rest of the sketch would undo is refused |
| Pattern | select sketch items and press Shift+P (or Modify → ⁂ Pattern). **Linear**: Count, Spacing (from one copy to the next) and Direction. **Circular**: Count and Angle (360°: evenly round), turned about the one point selected with the items, or the origin. The copies stay tied to the original: resize or move it and they follow. The spacing (or the angle between the first two) stays as a dimension on a dashed line, to change later |
| Project model edges | ⬚ Project (J) in a sketch: click an edge of the model, or a face for all its edges. Each comes in as dashed purple reference geometry held where the edge falls on the sketch plane (straight edges, and round ones facing the sketch); snap to it and dimension from it. When earlier steps change the part, it moves with the edge and the sketch follows; if the edge is gone, the sketch's step says which one |
| Construction geometry | select lines, circles or arcs and press Q (or Modify ▾ → Construction): they turn dashed and still work for snapping and constraints, but never make regions. Q again makes them normal |
| Snapping while drawing | points snap to existing points, line midpoints, lines and circles, and to being level with or straight above another point (or the line's start), shown by a marker, dashed guides, and the status bar. The snap becomes a constraint (coincident, midpoint, point on line or circle, horizontal/vertical), so the shape stays attached when the sketch changes. Otherwise points land on the grid, whose step is the Snap value scaled up (×2, ×5, ×10, …) when zoomed out. Hold Ctrl to place a point on the grid only, with no snapping or constraints |
| Exact size while drawing a line, rectangle, or circle | after the first click, type a size; Tab / Shift+Tab move between sizes (length and angle, width and height, diameter); Enter or a click places it. The sizes stay on the new shape (or on a line chain's last segment after Esc): retype or scrub them to resize it, click elsewhere to put them away |

Every modelling tool is in the line along the bottom of the view: **Sketch**, **Create**, and **Modify** in the model, and **Draw**, **Constrain**, **Modify**, snap, **Extrude**, and **Exit sketch** while sketching (file, variables, undo, units, and theme stay in the top bar). Workflow: **Sketch ▾** and pick a plane (or select a face and pick "On selected face"), draw, add constraints, **✓ Exit sketch**, then **Create ▾** → **Extrude**, **Revolve**, **Sweep**, or **Loft**. Revolve uses the sketch U or V axis; sweep uses a connected line sketch as its path; loft uses two or more ordered sketch sections. Select a face for **Modify ▾ → Push/Pull**, or edges for **Fillet**/**Chamfer**. Select a body for **Move body** or **Mirror body**. Extrude, Revolve, Push/Pull, Fillet, Chamfer, Move, Mirror, sketch dimensions, and editing any of them open a settings bar along the bottom of the view: the model previews as you type or drag a value sideways, click an option word (Auto/Add/Cut, the axis) to switch it, then ✓ or Enter to keep it, ✕ or Esc to cancel. Double-click a feature to edit it. Every number field, in dialogs and on the model, accepts units (`2in`, `5cm`), arithmetic (`40/3 + 2`), and variables (`wall * 2`); plain numbers are in the display unit, and variables are millimetres.

## Saving and recovery

Saving writes the project in one step: the new file is written beside the old one and swapped in only when it is complete, so a crash or a full disk never leaves a half-written project, and the previous version is kept as `<name>.rcad.bak`. Every minute, unsaved changes are also copied to a recovery folder (`~/.local/share/rcad/recovery` on Linux), never to the project itself. If rCad closes without saving, the next start offers to restore that copy (Restore, Discard, or Not now). Saving, opening another project, or closing normally removes it.

## Limitations

Push/pull faces and fillet/chamfer edges are found again after upstream edits by a geometric signature (type, position, size, direction, neighbouring faces), so they follow a face or edge that grows or moves along its normal, such as a height or width change. When the reference can't be found, or two faces or edges match equally well, the feature fails with a message in the feature list instead of using a different face or edge; one that moved sideways to a new place has to be redone. Moved and mirrored bodies are found again by their centre and size, so they follow a body that grows or shifts by less than its own extent. A sketch on a face keeps its plane where it was drawn. Push/pull supports planar faces only.

## Tests

```sh
pytest
```
