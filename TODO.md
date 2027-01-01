# rCad TODO

## P0: Correctness and stability

- [x] Fix expression-constraint creation: append the new constraint before solving, then verify it survives rebuild, undo/redo, and save/load.
- [x] Make variable edits re-solve dependent expressions, rebuild the model, and mark the document dirty. Test editing a variable and confirming the updated geometry is saved.
- [x] Scope sketch undo/redo history to the sketch being edited, or clear/switch histories safely when entering another sketch. Test undo and redo after moving between sketches.
- [x] Fix fillet result-edge ownership for circular and mixed edge selections. Keep metadata associated with each selected edge instead of relying on a shortened parallel direction list. Verify multiple fillets remain independently editable after rebuild and save/load.
- [x] Replace midpoint-only face and edge references with stable references or deterministic geometric signatures. When an upstream edit removes or makes a reference ambiguous, report which feature needs repair instead of silently binding to a different entity.
- [x] Format live extrude and fillet labels in the selected display units, matching sketch dimensions and dialogs.
- [x] Expand edge-operation regression coverage: circular edges, mixed circular and straight selections, seams, disconnected solids, invalid radii, edits to earlier features, undo/redo, and save/load.

## P1: Interaction and sketching

- [x] Unify direct manipulation for extrude, push/pull, fillet, and chamfer with live previews and precise numeric entry; reduce the split between drag interactions and dialogs.
- [x] Add smart snapping and optional auto-constraints for endpoints, midpoints, centers, and alignments.
- [x] Snap to tangency: a tangent arc tool, and lines drawn on from an arc's end snap along its tangent.
- [x] Tangent snapping between free lines and circles (a line touching a circle; needs a tangent constraint for full circles).
- [x] Make displayed sketch dimensions editable on-canvas and open the corresponding constraint editor when selected.
- [x] Offer context-aware actions based on the current selection, and add direct drag editing for chamfer to complement the existing fillet interaction.
- [x] Add sketch arcs and construction geometry. Support closed profiles that combine lines, arcs, and circles.
- [x] Add a trim tool (click a piece, or drag across several).
- [x] Add an offset tool for lines, arcs and circles (one dimension edits the whole offset).
- [x] Add a split tool; link an offset circle's radius to its original's.
- [x] Project model edges into a sketch (J): held reference geometry that follows the part on rebuild.
- [x] Add radius, tangent (line–arc and arc–arc), and concentric sketch constraints.
- [x] Add an angle constraint, equal radius, and expression support for dimensions other than distance (any dimension typed with a variable keeps the formula).

## P1: Feel and flow (ideas from superGeometry.app)

Interaction ideas taken from superGeometry.app's README (Nov 2026). Several of them describe how to do the P1 interaction items above.

- [x] Type while dragging: every drag or draw shows a value box by the pointer that stays after release. Typing a number goes into it, Tab moves to the next size, Enter confirms, and dragging the box left or right scrubs the value. Every number field accepts units (`2in`, `5cm`), arithmetic (`40/3 + 2`), and variables (`wall * 2`).
- [x] Replace feature dialogs with a tool bar that becomes the active tool's settings: values you can tap and type or drag, option words to toggle, a tick to finish and a cross to cancel (sweep, loft and sketch expressions were the last dialogs; long lists open as a menu).
- [x] Quick buttons beside the current selection: its two likeliest next tools (flat face → Sketch, Push/Pull; edge → Fillet, Chamfer; body → Move, Mirror), then Delete and More. Show only the tools that apply to the selection.
- [x] Hover previews: with the pointer over a tool button, draw a dashed preview of what it would do to the current selection before the tool starts (fillet, chamfer, push/pull, offset, thicken, shell, extrude and revolve).
- [x] Sketch regions: overlapping closed shapes split into separately selectable regions. Clicking a region shows the extrude arrow right away, the region itself can be dragged, more regions can be added while the distance is still 0, and construction geometry never makes regions (`Sketch._curves` leaves construction geometry out).
- [x] Auto extrude operation: decide new body, add, or cut from the drag direction (on a plane, up is a new body and down is a cut; on a face, out adds and in cuts), with an explicit override. Start at the last-used distance.
- [x] Right-click steps back: first a half-finished entity or pick, then the active tool, then out of the sketch. With something selected, right-click opens its tools at the pointer.
- [x] Selection shortcuts: double-click selects the whole body, Ctrl+A selects everything, drag a box on empty space to select several, and a tag names what is picked.
- [x] Navigation: 90° turn buttons on the view cube, double-click the cube to fit, and saved views.
- [x] Navigation: mouse presets matching other CAD programs (Onshape, Fusion 360, SolidWorks, Blender, FreeCAD, Rhino), zoom at the pointer, and a settable orbit centre.
- [x] Smooth onboarding: a new project opens in a sketch on XY looking down with Line active, and leaving a sketch swings to a three-quarter view.
- [x] Strict constraints: refuse a constraint or typed value that contradicts the existing ones, with a message, instead of distorting the sketch. Draw constraint marks small, faint, and colour-coded by kind, and keep them from catching clicks meant for geometry.
- [x] Grid snapping whose step follows the zoom level (for example 1, 5, or 10 mm).
- [x] Variable tags on the model: show where each variable acts, and let a tag be clicked to type a value or dragged to change it with the model following live (step sizes typed with variables now follow them too).
- [x] History panel: hovering a step outlines the faces and edges it uses, a check box switches a step off (the steps built from it fail and say why), and a failed step turns red and says why.
- [x] History panel: group steps into folders that fold.
- [x] Run rebuilds off the UI thread, with a "Working…" indicator and a Stop button that cancels the rebuild and reverts the change that started it.
- [x] A keyboard shortcut set for the model and the sketch, with a cheat sheet (? or F1).
- [x] A short built-in tutorial that walks through a first part (🎓 Tutorial: eight steps that tick off as they are done).
- [x] Tutorials for the major features (🎓 Tutorials…: eleven, each from a project made for it), with a why on each step, the named ribbon button outlined, finished ones ticked and the next one offered.

## P1: Modeling

- [x] Add a revolve feature using a sketch profile and selectable axis. Cover add/cut modes, rebuilds, and project-file round trips.
- [x] Add sweep and loft features with selectable paths/sections, add/cut modes, rebuilds, and project-file round trips.
- [x] Add an offset-face operation (shell, thicken and offset face report their failures on the step).
- [x] Add explicit boolean intersection and body-aware union/subtract (a Combine step; extrude/revolve can make a new body that stays apart).
- [x] Add construction planes (offset, midway, angled about an edge) and axes (round edge/face, straight edge, two faces, two centres); sketches, patterns and revolves can use them.
- [x] Mirror a step across a world or construction plane; mirror bodies across, and turn them about, construction planes and axes.
- [x] Split body by a plane (world, construction or a picked face; keep both or one side); mirror across a picked face directly.
- [x] Extend push/pull beyond planar faces: a curved face is dragged (or typed) out or in along its normal as an Offset face step; a round face can't be moved past its own axis.
- [x] Extrude taper: an angle the sides lean in (or out, when negative) toward the far end, for draft and for a pyramid or cone in one step; holes in the profile lean the other way so every wall drafts alike.
- [x] Revolve with travel along the axis for threads and springs (angles above 360°).
- [x] Hole tool with ISO screw presets (M2 to M12; plain, counterbore, countersink), through or to a depth, with editable sizes and positions measured from the nearest edges.
- [x] Thread tool for round faces and holes, using the ISO coarse pitch by default, with a left-hand option and a lead-in at free ends.
- [x] Delete a face, fillet, or chamfer so the neighbouring faces extend until they meet.
- [x] Move/rotate gimbals for bodies (with a Copy option) and for faces (Tilt face: a ring turns a flat face about one of its edges).
- [x] Turn a face about any axis on its plane (a straight edge of it or a construction axis); line a flat face up with another flat face or a construction plane (Flush), a gap off it if wanted.
- [x] Turn a face about any construction axis, off its plane too.
- [x] Move a face sideways (Slide face: a boss's top or a pocket's floor, with what it bounds); replace a flat face with a curved surface (Curve face: dome or barrel, out or in).
- [x] Sketch polygon (any number of sides, stays regular) and sketch fillet (a corner rounded by a tangent arc with a radius dimension).
- [x] Sketch move/rotate/scale (M) and linear and circular sketch patterns (Shift+P) whose copies stay tied to the original.
- [x] Sketch splines through points (closed loops, tangent to a line at an end, DXF/SVG in and out).
- [x] Trim splines (and trim other curves where splines cross them); snap onto splines.
- [x] Offset and mirror splines.
- [x] Sketch Mirror as a tool: click the mirror line, then what to mirror, each image shown as it is clicked.
- [x] Holding a point on a spline.
- [x] Sketch ellipses (drawn, constrained by their centre and axis ends, patterned, mirrored, exported to DXF).
- [x] More sketch tools: freehand strokes cleaned up into lines, arcs and curves; trim, split and offset for ellipses.
- [x] Elliptical arcs, so a trimmed ellipse stays an ellipse; a point held on an ellipse.
- [x] Sketch chamfer: equal, two distances, or distance and angle; one corner or a whole outline.
- [x] Per-body colour and transparency, plus isolate.
- [x] Export 3MF, keeping each body apart with its name and colour.
- [x] Export sketches as DXF, with construction geometry on its own layer.

## P2: Workflow and inspection

- [x] Extend feature history with rollback, reorder, and rename operations, while preserving dependency checks and recovery from invalid downstream features.
- [x] Replace the flat Layers list with a structured items panel for bodies, sketches, planes, and folders, including visibility controls (the list is now History, beside Items).
- [x] Measurements of the selection (length, Ø, area, distance, gap, angle, volume, size) in the selection tag.
- [x] Pick model corners: measure to and between them; planes through three and axes through two.
- [x] A draggable section plane (display only; capped, hatched cuts).
- [x] Measuring to sketch points (measurements of the sketch selection in the tag).
- [x] Add display styles (shaded, with edges, hidden lines, wireframe; smooth shading) and improve selection with box selection and tangent-chain/loop picking.
- [x] Import STEP solids (units converted to mm, every body kept, stored in the project as a history step).
- [x] Import DXF/SVG drawings into a sketch.
- [x] Import IGES and BREP solids and STL meshes (made solid).
- [x] Import 3MF: every body where its plate puts it, in mm, with its name and colour.
- [x] Edit an imported part in its step: scale, simplify a mesh, make its many-sided holes and pins round, fill small holes, remove small rounds.
- [x] Drawing in a sketch snaps to the model (corners, middles, centres, edges) and is held to it.
- [x] Make a mesh's many-sided holes round when they end in a chamfer, countersink or drill point, or on a slope.
- [ ] ...and when their rim is rounded.
- [x] Add atomic project saves, autosave, and crash recovery.
- [x] Offer unsaved work in a notice in the view's corner and File → Recover unsaved work, not a pop-up at the start.
- [x] File → Open recent: the last ten projects opened or saved.
- [x] Update the README controls and workflow documentation to cover undo/redo, variables, expressions, and the implemented direct-manipulation tools ("A part from start to finish").
- [x] Improve recovery from failed history features: identify the failing feature in the tree, preserve the last valid model, and make it straightforward to edit or suppress the failure.
- [x] Add end-to-end smoke coverage for opening, editing, saving, and exporting a representative project, alongside the existing focused unit and GUI tests (tests/test_end_to_end.py; it found undo snapshots sharing a step's references, now copied).

## P3: Larger projects

- [x] Add 2D drawings with generated views and dimensions (front, top, side and 3D views, hidden lines, overall sizes and hole Ø, title block; PDF, SVG, DXF).
- [x] Drawings: section views and several sheets kept in the project.
- [x] Drawings: detail views, dimensions picked by hand, sections through other planes (offset, or a construction plane square to the view).
- [x] Drawings: dimensions that follow the corners, circles and edges they were put on; radius, diameter and angle dimensions.
- [x] Drawings: sections through planes at an angle (looked at square onto the plane).
- [x] Add assemblies with components and joints (components from projects or STEP and other files, updated from their files; hinge, slider, cylindrical and fixed joints that chain; an interference check).
- [x] Assemblies: joint limits, mates that put a face on a face (face to face or flush, a gap apart), and an exploded view.
- [x] Assemblies: an exploded view kept with the project (out every way or along X, Y or Z), and drawn on drawing sheets that ask for it.
- [x] Assemblies: mates between edges or axes (a pin in a hole): round faces, round or straight edges; rims put their centres together.
- [x] Add rendering with materials and lighting (body materials, a Rendered display style with three lights and a ground shadow, Save image).
- [x] Add sketch text and reference images.
- [x] Variants of a part: named sets of variable values kept with the project, switched from the Variables bar, and exported each as its own file.
- [x] Assemblies: drive a joint through its range with a slider, play it to and fro, and sweep it for overlaps (▶ Drive).
- [x] Drawings: a parts list (item, name, quantity, material, mass; alike bodies counted together) with numbered balloons on the 3D view.
- [x] The bill of materials as CSV, and the centre of gravity marked in the view (⚖ Mass).
- [x] Materials of the project's own (name, colour, density, shine, see-through), listed with the built-in ones and used by the view, ⚖ Mass and parts lists.
- [x] Mass properties: densities from the materials (or a body's own), each body's mass, and the mass, centre of gravity and moments of inertia of all the bodies or the selected ones (⚖ Mass; the selection tag).
- [x] Sheet metal: a plate from a sketch's outline (thickness, bend radius, K-factor), flanges bent up or down on its straight edges, and the flat pattern saved as DXF with its bend lines.
- [x] Draft and overhang analysis: faces coloured by their angle to a pull or build direction, with a key counting them.
- [x] Coupled joints: gears, rack and pinion, and screws, moving with the joint they follow (and driven with it).
- [x] Drawings: tolerances on dimensions (±, deviations, limits, fits) and symbols (surface finish, datums, geometric tolerance frames).
- [x] A Python console with the model at hand, and macros kept with the project (asked about before one from a file first runs).
- [x] Pen and touch input: pinch zoom, two-finger pan and roll, touchpad gestures, long press for right-click.

- [x] Sheet metal: corner reliefs where two flanges meet, flanges on a flange, hems and jogs, and the flat pattern on a drawing sheet.
- [x] Script steps: a Python script that builds its shape again on every rebuild, with the variables at hand (a project's scripts asked about before they run).
- [x] Standard parts: ISO screws, nuts, washers, dowel pins and ball bearings as components, into a selected hole, their size and length changed afterwards.
- [x] Wall thickness and clearance checks: faces coloured where a wall is too thin or a gap too narrow.

- [x] Standard parts: threads drawn on them (as the Thread tool makes), and inch sizes (UNC threads in the Thread tool too).
- [x] Sheet metal: flanges on part of an edge (with bend reliefs), and on a flange's side edges (tabs).
- [x] Bolt patterns: a standard part into every hole like the picked one at once, with washers and a nut on the far side.
- [x] Settings: the theme, units for new projects, autosave, and changeable keyboard shortcuts (single keys and Ctrl ones).
- [x] The test suite back to a few minutes: a new window no longer restyles every window already open.

- [x] Standard parts: inch dowel pins and bearings, metric fine threads, set screws and shoulder screws; the size that fits the picked hole.
- [x] Drawings: hole callouts (THRU, DEEP, counterbore, countersink, thread), centre lines and marks, numbered notes.
- [x] Ribs from a sketched line, and lettering raised on or cut into a flat face or round a rod.
- [x] A face or edge that moved sideways (a boss moved across the part) is found by its likeness, when it is the one look-alike.
- [x] Every tutorial walked through with real clicks and keys: fixed what they found (a dimension typed a key at a time, the background rebuild mixing up answers, a rod's seam taking clicks, bolting a hole twice, rims for Pattern/Mirror/Thread, the steps' wording).

- [x] Rework the window: a ribbon of tabs along the top (every tool a labelled button with its icon, the sketch's own tabs while sketching), one set of drawn icons for light and dark, a History panel with each step's icon and the picked step's details, and a refreshed light and dark look.
- [x] The sketch's ribbon tabs fit without a scrollbar: Constrain in captioned columns of small tools, the tab bar sized for the bold open tab, and icons alone when a tab is still too wide.
- [x] Icons for the selection's right-click menu and the settings bar's choices and buttons.

## Foundations and release readiness

- [x] Replace immediate-mode OpenGL rendering of the model with buffered geometry and shaders (vertex, normal, colour and index buffers; edges as one multi-draw; per-pixel lighting; falls back to the old way), keeping selection and overlays as they were.
- [x] Move the overlays (sketch geometry, previews, grid, plane outlines, gimbals) onto buffers too: gathered with numpy and drawn a batch at a time.
- [x] Picking on the graphics card for big models (a triangle-number buffer read back once a view; the hit worked out exactly from the triangles round the pointer).
- [x] Pick edges and corners on the graphics card too (a buffer of the edges and corners that can be seen), and pick through a section's cut on the card.
- [x] Split the large application module into focused UI, interaction, and document modules without changing behavior (mixins on MainWindow: `constraints`, `selection`, `model_tools`, `sessions`, `files`, `dialogs`).
- [x] The sketch editor is an object of its own (`sketch_editor.SketchEditor`, `MainWindow.sketcher`): it holds what is being drawn and reaches the window through `win`; the window keeps its commands as one-line calls and `tool`/`pending` as properties.
- [x] Constraints are an object of their own too (`constraints.ConstraintEditor`, `MainWindow.constraint_editor`); the window keeps its commands as one-line calls.
- [x] The spline, chamfer, split and mirror sketch tools are objects too (`window.spline_tool`, `window.chamfer_tool`, `window.split_tool`, `window.mirror_tool`); the chamfer tool remembers its last settings per window.
- [x] The assembly is an object too (`assembly.Assembly`, `window.assembly`: components, joints, mates, exploding, interference).
- [x] The model-side mixins are objects too: `model_tools.ModelTools` (`window.model_tools`), `selection.Selection` (`window.selector`) and `sessions.ToolSessions` (`window.sessions`); the window forwards their commands with `_forward`.
- [x] Review dependency licensing, including the SolveSpace/libslvs integration (LICENSES.md; `python -m rcad.licenses` and tests/test_licenses.py catch unreviewed dependencies).
- [x] Choose rCad's licence: GPL-3.0-or-later (LICENSE, `license` in pyproject.toml).
- [x] Installable builds: a one-folder PyInstaller build for Linux and Windows (`packaging/build.py`, a GitHub workflow) with the licence texts collected into it, a self-test, and an About window naming the licences.
- [x] Settle the missing licence texts: the Open CASCADE LGPL exception, bd-materials' licence (Apache-2.0 by its repository) and PyOpenGL's BSD notice, taken from their sources into `packaging/licenses/`.
- [x] Try the Windows build: the GitHub workflow builds it (582 MB, a 266 MB zip) and its self-test passes on Windows Server 2022; colorama, which only Windows brings, is reviewed under both spellings of its licence.
- [ ] Run the Windows build on a desktop with a screen (the workflow only runs its self-test, offscreen).
- [x] Bug reporting: a log of unexpected errors and crashes (the rebuild process's too), a notice, File → Report a bug…, and a GitHub issue form.
- [x] Show or hide the Top, Front and Right planes one by one (the Items panel, or right-click → Hide).
- [x] A sketch on a face moves with it (`sketch_face`; right-click its step to let go of the face, or take one up).
- [x] Snap to the model when a point is dragged too, and to the centres of a mesh's many-sided holes.
- [x] Keep which reference planes are shown, and Snap to model, between runs.
- [x] Bug reports and About name the commit an installed build was made from.
- [ ] Check on Windows whether another rCad is still running (recovery.py's `_alive` uses `os.kill(pid, 0)`, which means something else there), so its unsaved work isn't offered.

## UI overhaul (branch ui-overhaul)

- [x] One set of colours for every widget and card (`style.py`), light and dark.
- [x] A Home tab with the everyday tools; steps and constraints named in words (`step_rows.py`).
- [x] A calmer 3D view, and a camera that glides.
- [x] Tools that say what to pick, instead of a message box when nothing fits is selected (`picks.py`).
- [x] The remaining boxes (a step that failed, Interference, Sweep, files that can't be read) as cards too.
- [x] Shortcut keys in the tooltips, and a search for tools by name (`tool_search.py`).
- [x] A Cut tool (an extrude taken away), and which bodies an extrude joins or cuts (`merge_scope.py`).
- [x] Unchecked boxes in the History and Items lists that can be seen in the light theme.
- [x] The same choice of bodies for Revolve, Sweep, Loft and Hole; a cut "through all".
- [x] A status bar that says what the mouse does now (`mouse_hints.py`).
- [x] Faster changes to parts of thousands of faces (`shape_cache.py`); a heavy mesh is offered simplified; slivers a
  cut leaves are pointed out.
- [x] Settings, Variables, 2D drawing and the other windows in the same style (`windows.py`).
- [x] Drawn icons under the view cube; dimension and constraint marks in the shared colours.
- [x] Lines of the model that can be muted: picked ones, and those between nearly flat faces (`muted_lines.py`).
