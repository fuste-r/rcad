"""What is picked: clicks, hover, double-click and box selection, sketch regions, the quick buttons,
right-click, and the selection tag."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu

from . import datum, icons, mass, measure, refs, sketch_measure
from .camera import ray_plane


class Selection:
    """What is picked: clicks, hover, double-click and box selection, sketch regions, the quick buttons, right-click, and the selection tag. The window's `selector`; it reaches the window through `win`."""

    def __init__(self, win):
        self.win = win
        self.sketch_under = None  # the sketch item under the pointer, (kind, index)

    def _update_regions(self):
        """Refresh the fill for selected and hovered sketch regions (hover_region = (feature index, region))."""
        fills = []
        arrow = None
        for i, f in enumerate(self.win.doc.features):
            if f.kind != "sketch":
                continue
            shown = i == self.win.sketch_index if self.win.mode == "sketch" else f.visible
            if not shown:
                continue
            chosen = f.sketch.selected_regions()
            chosen_fills = [f.sketch.region_triangles(r) for r in sorted(chosen)]
            fills += [(t, (1.0, 0.55, 0.15, 0.45)) for t in chosen_fills]
            if i == self.win.region_sketch and chosen_fills:
                self.win._region_anchor = chosen_fills[0].reshape(-1, 3).mean(axis=0)
                if self.win.mode == "model":
                    arrow = (np.concatenate(chosen_fills).reshape(-1, 3).mean(axis=0), np.array(f.sketch.plane.normal, float))
            if self.win.hover_region is not None and self.win.hover_region[0] == i and self.win.hover_region[1] not in chosen:
                fills.append((f.sketch.region_triangles(self.win.hover_region[1]), (0.95, 0.9, 0.3, 0.35)))
        self.win.view.region_fill = fills
        self.win.view.region_arrow = arrow
        self._refresh_quick()
        self._refresh_tag()
        self.win.view.update()
        self.win.picks.selection_changed()

    def _quick_spec(self):
        """(key, world anchor, likeliest tools, more tools, delete tool) for the selection, or None."""
        if self.win._session is not None or self.win.tool_bar.active:
            return None
        v = self.win.view
        if self.win.mode == "sketch":
            if self.win.tool == "mirror":
                return self.win.mirror_tool.quick_spec()
            if self.win.tool != "select" or not v.sketch_sel or self.win.sketch is None:
                return None
            sk = self.win.sketch
            sel = sorted(v.sketch_sel)
            pts = [i for k, i in sel if k == "p"]
            lines = [i for k, i in sel if k == "l"]
            circles = [i for k, i in sel if k == "c"]
            arcs = [i for k, i in sel if k == "a"]
            splines = [i for k, i in sel if k == "s"]
            ellipses = [i for k, i in sel if k == "e"]
            texts = [i for k, i in sel if k == "t"]
            images = [i for k, i in sel if k == "i"]
            if images and len(sel) == 1:  # a reference image: change it, size it from two points, or remove it
                k = images[0]
                anchor = np.asarray(sk.plane.to3d(*sk.image_corners(k)[2]), float)
                tools = [("🖼 Edit image", lambda k=k: self.win.edit_reference_image(k),
                          "Width, turn, place and opacity (or double-click its frame)"),
                         ("📏 Scale", lambda k=k: self.win.scale_reference_image(k),
                          "Size it from two points on the picture whose real distance you know")]
                return ("sketch", tuple(sel)), anchor, tools, [], ("🗑", self.win.delete_selection, "Remove the image")
            try:
                uvs = [sk.points[i] for i in pts]
                uvs += [np.mean([sk.points[a], sk.points[b]], axis=0) for a, b in (sk.lines[i] for i in lines)]
                uvs += [sk.points[sk.circles[i][0]] for i in circles]
                uvs += [sk.arc_polyline(i, 3)[1] for i in arcs]
                uvs += [sk.spline_polyline(i, 3)[1] for i in splines]
                uvs += [sk.ellipse_polyline(i, 3)[1] for i in ellipses]
                uvs += [((b[0] + b[2]) / 2, b[3]) for i in texts if (b := sk.text_box(i))]
            except IndexError:
                return None
            if not uvs:
                return None
            anchor = np.asarray(sk.plane.to3d(*np.mean(uvs, axis=0)), float)
            tools = [(self.win.CONSTRAINT_LABELS[k], lambda k=k: self.win.add_constraint(k), f"Add a {k} constraint")
                     for k in self.win.constraint_editor.quick_kinds(pts, lines, circles, arcs, splines, ellipses)]
            if len(texts) == 1 and len(sel) == 1:
                tools.insert(0, ("✎ Edit text", lambda i=texts[0]: self.win.edit_sketch_text(i),
                                 "Change the words, size, angle, font or style (or double-click the text)"))
            more = tools[2:]
            curves = [(k, i) for k, i in sel if k != "p"]
            if texts and not (lines or circles or arcs or splines):
                on = not all(sk.is_construction(k, i) for k, i in curves)
                more.append(("┄ Construction" if on else "━ Normal geometry", self.win.toggle_construction,
                             "Reference text: dashed, never part of a region"))
                more.append(("✥ Move", self.win.move_sketch_selection, "Move, turn or scale the selection (M)"))
                more.append(("⁂ Pattern", self.win.pattern_sketch_selection,
                             "Copies in a row, or round the point selected with them (Shift+P)"))
            if lines or circles or arcs or splines:
                on = not all(sk.is_construction(k, i) for k, i in curves)
                more.append(("┄ Construction" if on else "━ Normal geometry", self.win.toggle_construction,
                             "Reference geometry: dashed, for snapping and constraints, never part of a region"
                             if on else "Make the selected reference geometry normal again (Q)"))
            if lines or circles or arcs or splines:
                more.append(("⧉ Offset", self.win.offset_selection,
                             "A parallel copy at a distance that stays at that distance"))
            if lines or circles or arcs or splines:
                more.append(("✥ Move", self.win.move_sketch_selection, "Move, turn or scale the selection (M)"))
                more.append(("⁂ Pattern", self.win.pattern_sketch_selection,
                             "Copies in a row, or round the point selected with them (Shift+P)"))
            if self.win.split_tool.splittable(curves if (lines or circles or arcs or splines) else []):
                more.append(("⋮ Split", self.win.sketch_split, "Split the selected curves where others cross them (Shift+T)"))
            if self.win.chamfer_tool.selected_corners():
                more.append(("◸ Chamfer", self.win.sketch_chamfer, "Bevel the selected corners (Shift+G)"))
            delete = ("🗑", self.win.delete_selection, "Delete the selected sketch items")
            return ("sketch", tuple(sel)), anchor, tools[:2], more, delete
        if v.sel_plane is not None:
            name = v.sel_plane
            step = self.win.plane_step(name)
            c, _, u, up, half = v.plane_frame(name)  # beside the corner across from the plane's name
            anchor = c + (u - up) * half * 0.8
            if step is not None:
                tools = [("✏️ Sketch", lambda i=step: self.win.sketch_on_step(i), "Start a sketch on this plane"),
                         ("▱ Plane", self.win.construct_plane, "Another plane, offset from this one")]
                delete = ("🗑", lambda i=step: self.win._delete_feature_at(i), "Delete this plane step")
                more = [("👁 Hide", lambda i=step: self.win.show_items([("step", i)], False),
                         "Hide this plane (its check box in the Items panel shows it again)")]
                return ("plane", name), anchor, tools, more, delete
            tools = [("✏️ Sketch", lambda name=name: self.win._sketch_on_plane(name), f"Start a sketch on the {name} plane"),
                     ("▱ Plane", self.win.construct_plane, f"A construction plane offset from the {name} plane")]
            more = [("👁 Hide", lambda name=name: self.win.show_items([("ref", name)], False),
                     f"Hide the {name} plane (its check box in the Items panel shows it again)")]
            return ("plane", name), anchor, tools, more, None
        mesh = self.win.doc.mesh
        if v.sel_verts and mesh is not None:  # corners: build planes and axes through them
            pts = sorted(k for k in v.sel_verts if 0 <= k < len(mesh.points))
            if not pts:
                return None
            tools = []
            if len(pts) == 3 and not (v.sel_faces or v.sel_edges):
                tools.append(("▱ Plane", self.win.construct_plane, "A construction plane through these three points"))
            if len(pts) == 2 and not (v.sel_faces or v.sel_edges):
                tools.append(("⟋ Axis", self.win.construct_axis, "A construction axis through these two points"))
            return ("points", tuple(pts)), np.asarray(mesh.points[pts[0]], float), tools, [], None
        bodies = self._selected_bodies()
        if bodies:
            faces = sorted(set().union(*(self._body_faces(b) for b in bodies)))
            anchor = np.max([mesh.faces[f].center for f in faces], axis=0)  # beside the body's far corner
            tools = [("✥ Move", self.win.move_bodies, "Move or rotate the selected bodies (or a copy)"),
                     ("⇋ Mirror", self.win.mirror_bodies, "Mirror the selected bodies across a plane")]
            more = [("⫽ Split", self.win.split_bodies, "Cut the selected bodies in two along a plane")]
            if len(bodies) == 1 and len(mesh.face_body) and max(mesh.face_body) > 0:
                more.insert(0, ("⚙ Joint", self.win.add_joint, "Join this body to another: a hinge or slider on a "
                                "construction axis, or fixed; it moves with the body it hangs on"))
            if len(bodies) > 1:
                tools += [("∪ Union", lambda: self.win.combine_bodies("union"), "Union: join the selected bodies into one"),
                          ("− Subtract", lambda: self.win.combine_bodies("subtract"),
                           "Subtract: take the other bodies away from the largest"),
                          ("∩ Intersect", lambda: self.win.combine_bodies("intersect"),
                           "Intersect: keep only what the selected bodies share")]
            more += self.win.body_look_tools(bodies)
            return ("bodies", tuple(bodies), tuple(label for label, _, _ in more)), anchor, tools, more, None
        if v.sel_edges and not v.sel_faces and mesh is not None:
            edges = sorted(e for e in v.sel_edges if 0 <= e < len(mesh.edges))
            if not edges:
                return None
            owners = {self._edge_owner(e) for e in edges}
            delete = None
            if len(owners) == 1 and None not in owners:
                i = owners.pop()
                delete = ("🗑", lambda i=i: self.win._delete_feature_at(i),
                          f"Delete the {self.win.doc.features[i].kind} this edge belongs to")
            tools = [("◐ Fillet", self.win.fillet, "Round the selected edges"),
                     ("◺ Chamfer", self.win.chamfer, "Bevel the selected edges")]
            more = []
            if len(edges) == 1 and refs._line_dir(mesh._edge_shapes[edges[0]]) is not None:
                more.append(("▱ Plane", self.win.construct_plane, "A construction plane turned about this edge"))
            if len(edges) == 2 and self.win.mate_kind() == "axis":
                more.append(("⧉ Mate", self.win.mate, "Line one body's edge up with the other's (a pin in a hole); "
                             "it then moves with the other body"))
            if len(edges) <= 2:
                more.append(("⟋ Axis", self.win.construct_axis, "A construction axis along this edge, of this round "
                             "edge, or through the centres of two round edges"))
            more += [("⤳ Tangent chain", self.select_tangent_chain, "Add the edges joined smoothly to these "
                      "(double-click an edge does this too)"),
                     ("◯ Loop", self.select_loop, "Add the rest of the loop round the face facing you")]
            if set(edges) <= self.win.doc.muted_edges():
                more.append(("Show lines", lambda: self.win.mute_lines(False), "Draw these lines again"))
            else:
                more.append(("Mute lines", self.win.mute_lines, "Stop drawing these lines (saved with the project; they "
                             "still light up under the pointer). View → Show all lines brings them back"))
            return ("edges", tuple(edges)), np.asarray(mesh.edges[edges[0]].mid, float), tools, more, delete
        shell = [("◫ Shell", self.win.shell, "Hollow the body out, leaving the selected faces open"),
                 ("⇡ Thicken", self.win.thicken, "Grow the selected faces outward (or inward) by a thickness"),
                 ("⇱ Offset", self.win.offset_faces, "Move the selected faces out (or in), the faces around them "
                  "following")]
        remove = ("⌫ Delete face", self.win.delete_faces, "Remove the selected faces; the faces around them extend "
                  "to close the gap")
        if len(v.sel_faces) == 1 and not v.sel_edges and mesh is not None:
            face = next(iter(v.sel_faces))
            if not 0 <= face < len(mesh.faces):
                return None
            if mesh.faces[face].normal is None:  # curved: no sketch, push/pull or hole
                more = [("▦ Pattern", lambda: self.win.pattern(), "Repeat the step that made this face (e.g. a hole)"),
                        ("⇋ Mirror", lambda: self.win.mirror_step(), "Mirror the step that made this face across a plane"),
                        ("⟋ Axis", self.win.construct_axis, "A construction axis along this round face's axis")]
                if mesh._face_shapes[face].geom_type.name == "CYLINDER":
                    more.insert(0, ("🔩 Thread", self.win.thread, "An ISO thread on this round face (a rod's outside "
                                                             "or a hole's wall)"))
                more.append(remove)
                return ("face", face), np.asarray(mesh.faces[face].center, float), shell, more, None
            tools = [("✏️ Sketch", self.win._sketch_on_selected_face, "Start a sketch on this face"),
                     ("↕️ Push/Pull", self.win.pushpull, "Move this face along its normal")]
            more = [("⊚ Hole", self.win.hole, "A screw hole where you clicked on this face (ISO M2 to M12)")] + shell
            more.append(("⟀ Tilt", self.win.tilt_face, "Turn this face about one of its edges or an axis on it (a ring "
                         "turns it); the faces around it follow"))
            more.append(("⇆ Slide", self.win.slide_face, "Slide this face across its plane with the boss it tops or "
                         "the pocket it floors (arrows drag it)"))
            more.append(("◠ Curve", self.win.curve_face, "Make this face a dome or a barrel"))
            more.append(("▦ Pattern", lambda: self.win.pattern(), "Repeat the step that made this face"))
            more.append(("⇋ Mirror", lambda: self.win.mirror_step(), "Mirror the step that made this face across a plane"))
            more.append(("▱ Plane", self.win.construct_plane, "A construction plane offset from this face"))
            more.append(remove)
            return ("face", face), np.asarray(mesh.faces[face].center, float), tools, more, None
        if len(v.sel_faces) > 1 and not v.sel_edges and mesh is not None:
            faces = sorted(f for f in v.sel_faces if 0 <= f < len(mesh.faces))
            if faces:
                more = []
                if len(faces) == 2 and all(mesh.faces[f].normal is not None for f in faces):
                    more = [("⇶ Flush", self.win.flush_face, "Line one face up with the other: it moves, and turns if "
                             "need be, onto the other's plane"),
                            ("▱ Plane", self.win.construct_plane, "A construction plane midway between these faces"),
                            ("⟋ Axis", self.win.construct_axis, "A construction axis where these faces meet")]
                    if mesh.face_body[faces[0]] != mesh.face_body[faces[1]]:
                        more.insert(1, ("⧉ Mate", self.win.mate_faces, "Put one body's face onto the other's: face "
                                        "to face or flush, a gap apart; it then moves with the other body"))
                elif len(faces) == 2 and self.win.mate_kind() == "axis":
                    more = [("⧉ Mate", self.win.mate, "Line one body's round face up with the other's (a pin in a "
                             "hole): slid along and turned about it; it then moves with the other body")]
                more.append(remove)
                return ("faces", tuple(faces)), np.asarray(mesh.faces[faces[0]].center, float), shell, more, None
        feats = self.win.doc.features
        if (not v.sel_faces and not v.sel_edges and 0 <= self.win.region_sketch < len(feats)
                and feats[self.win.region_sketch].kind == "sketch"
                and feats[self.win.region_sketch].sketch.selected_regions() and self.win._region_anchor is not None):
            chosen = tuple(sorted(feats[self.win.region_sketch].sketch.selected_regions()))
            cut = [("⇊ Cut", self.win.extrude_cut, "Take the highlighted regions' shape away from the bodies")]
            tools = [("⇈ Extrude", self.win.extrude, "Extrude the highlighted regions"),
                     *(cut if self.win.doc.part is not None else []),
                     ("⟳ Revolve", self.win.revolve, "Revolve the highlighted regions")]
            more = [("↝ Sweep", self.win.sweep, "Sweep this profile along another sketch"),
                    ("⌁ Loft", self.win.loft, "Loft between sketch sections")]
            return ("region", self.win.region_sketch, chosen), self.win._region_anchor, tools, more, None
        return None

    def _refresh_quick(self):
        if self.win.mouse_hints is not None:
            self.win.mouse_hints.soon()
        spec = None if self.win.picks.asking else self._quick_spec()  # (a tool is waiting: it isn't the time for others)
        if spec is None:
            self.win.quick.clear()
            return
        key, anchor, primary, more, delete = spec
        self.win.quick.set_tools(key, anchor, primary, more, delete)
        self._place_quick()

    def _place_quick(self):
        """Keep the quick buttons beside the selection; hidden while the mouse drags."""
        q, v = self.win.quick, self.win.view
        if q.anchor is None or not q.buttons:
            q.hide()
            return
        if v._press is not None and v._dragged:
            q.hide()
            return
        s = v.camera.project(np.asarray(q.anchor, float).reshape(1, 3), v.width(), v.height())[0]
        if np.isnan(s[0]) or np.isnan(s[1]):
            q.hide()
            return
        q.place(float(s[0]), float(s[1]))

    def _edge_owner(self, edge: int) -> int | None:
        """Index of the fillet (by its rounded edges) or fillet/chamfer (by its picked edges) an edge belongs to."""
        i = self.win._find_fillet_by_edge(tuple(map(float, self.win.doc.mesh.edges[edge].mid)))
        return i if i is not None else self._feature_for_edge(edge)

    def _picking_regions_of(self, i: int) -> bool:
        """Only regions of sketch i are picked: a plain click on another of its regions adds it."""
        v, feats = self.win.view, self.win.doc.features
        geometry = v.sketch_sel if self.win.mode == "sketch" else (v.sel_faces or v.sel_edges)
        return (not geometry and i == self.win.region_sketch and 0 <= i < len(feats)
                and feats[i].kind == "sketch" and bool(feats[i].sketch.selected_regions()))

    def _pick_region(self, x, y):
        """Visible-sketch region under the cursor and not hidden behind a model face: (feature, region, (u, v))."""
        cam, w, h = self.win.view.camera, self.win.view.width(), self.win.view.height()
        o, d = cam.ray(x, y, w, h)
        face_t = self.win.view.pick_face_hit(x, y)[1]
        best = None
        for i, f in enumerate(self.win.doc.features):
            if f.kind != "sketch" or not f.visible:
                continue
            pl = f.sketch.plane
            p = ray_plane(o, d, pl.origin, np.array(pl.normal))
            if p is None:
                continue
            t = float(np.dot(p - o, d))
            uv = pl.to_uv(p)
            r = f.sketch.region_at(*uv)
            if r is not None and (face_t is None or t <= face_t + 1e-4 * cam.dist) and (best is None or t < best[0]):
                best = (t, i, r, uv)
        return None if best is None else best[1:]

    # ---- model mode
    def on_click(self, x, y, button, mods):
        if button == Qt.RightButton:
            self.step_back(x, y)
            return
        if button != Qt.LeftButton:
            return
        if self.win.mode == "sketch":
            self.win.sketcher.click(x, y, mods)
            return
        pick = (self.win._session or {}).get("pick")  # (the open tool's own picking, if it has any)
        if pick is not None and pick(x, y):
            return
        v = self.win.view
        ask = self.win.picks  # (a tool may be waiting for something: only that is picked)
        multi = bool(mods & Qt.ControlModifier) or ask.several
        vertex, edge = self._corner_or_edge(x, y)
        if ask.takes("body") and ask.asking:
            self._pick_body(v.pick_face(x, y), multi)
            return
        if vertex is not None:  # a corner: picked on its own, or added to the selection with Ctrl
            if not multi:
                self._clear_model_selection()
            v.sel_plane = None
            v.sel_verts.symmetric_difference_update({vertex})
            self._update_regions()
            return
        hit = None if edge is not None or ask.asking else self._pick_region(x, y)
        face, t = (None, None) if edge is not None or hit is not None else v.pick_face_hit(x, y)
        if face is not None:  # where on the face: a hole goes there
            o, d = v.camera.ray(x, y, v.width(), v.height())
            self.win._face_click = (face, tuple(map(float, np.asarray(o) + t * np.asarray(d))))
        if not ask.takes("face"):
            face = None
        adding = hit is not None and self._picking_regions_of(hit[0])  # more regions for the same extrude
        plane = None if edge is not None or hit is not None or face is not None or not ask.takes("plane") else v.pick_plane(x, y)
        if plane is not None:  # a plane is picked on its own; clicking it again drops it
            again = plane == v.sel_plane
            self._clear_model_selection()
            v.sel_plane = None if again else plane
            self._update_regions()
            return
        if not multi:
            v.sel_plane = None
        if not multi:
            v.sel_faces.clear()
            v.sel_edges.clear()
            v.sel_verts.clear()
            for j, f in enumerate(self.win.doc.features):
                if f.kind == "sketch" and (hit is None or j != hit[0]):
                    f.sketch.selection = []
        if edge is not None:
            v.sel_edges.symmetric_difference_update({edge})
        elif hit is not None:
            i, _, uv = hit
            self.win.doc.features[i].sketch.toggle_region(uv[0], uv[1], multi or adding)
            self.win.region_sketch = i
            self.win.mark_dirty()
        elif face is not None:
            v.sel_faces.symmetric_difference_update({face})
        self._update_regions()

    def _corner_or_edge(self, x, y) -> tuple[int | None, int | None]:
        """The corner or edge under the pointer (a corner wins over its edges, near it), of those a waiting
        tool can use."""
        v, ask = self.win.view, self.win.picks
        vertex, edge = v.pick_corner_or_edge(x, y) if ask.takes("corner") else (None, v.pick_edge(x, y))
        return vertex, edge if ask.takes("edge") else None

    def _pick_body(self, face: int | None, multi: bool):
        """A click on a body while a tool asks for bodies: pick it, or drop it again."""
        v, mesh = self.win.view, self.win.doc.mesh
        if face is None or mesh is None:
            return
        body = self._body_faces(mesh.face_body[face])
        had = body <= v.sel_faces
        if not multi:
            self._clear_model_selection()
        v.sel_faces.difference_update(body) if had else v.sel_faces.update(body)
        self._update_regions()

    # -- selection shortcuts
    def _clear_model_selection(self):
        self.win.view.sel_faces.clear()
        self.win.view.sel_edges.clear()
        self.win.view.sel_verts.clear()
        self.win.view.sel_plane = None
        for f in self.win.doc.features:
            if f.kind == "sketch":
                f.sketch.selection = []

    def _body_faces(self, body: int) -> set[int]:
        mesh = self.win.doc.mesh
        return {i for i, b in enumerate(mesh.face_body) if b == body}

    def _selected_bodies(self) -> list[int] | None:
        """The bodies whose every face is selected, when the selection is exactly those; else None."""
        v, mesh = self.win.view, self.win.doc.mesh
        if mesh is None or not v.sel_faces or v.sel_edges or v.sel_verts or self.win.mode != "model":
            return None
        faces = {f for f in v.sel_faces if 0 <= f < len(mesh.faces)}
        bodies = sorted({mesh.face_body[f] for f in faces})
        if not bodies or faces != set().union(*(self._body_faces(b) for b in bodies)):
            return None
        return bodies

    def on_double_click(self, x, y, mods):
        """Double-click: an edge's tangent chain, or the whole body of a face; in a sketch the
        connected chain of lines (or the circle). Drawing tools treat it as two clicks. Ctrl adds to
        the selection."""
        v, add = self.win.view, bool(mods & Qt.ControlModifier)
        if self.win.mode == "sketch":
            hit = v.pick_sketch(x, y) if self.win.tool == "select" else None
            if hit is None:
                self.on_click(x, y, Qt.LeftButton, mods)
                return
            if hit[0] == "t":  # a text: change its words, size or font
                self.win.edit_sketch_text(hit[1])
                return
            if hit[0] == "i":  # a reference image's frame
                self.win.edit_reference_image(hit[1])
                return
            chain = self.win.sketcher.chain(hit)
            if not add:
                v.sketch_sel.clear()
            v.sketch_sel |= chain
            self._update_regions()
            return
        if (self.win._session or {}).get("pick") is not None and self.win.tool_bar.values() \
                and self.win.tool_bar.values().get("scope") == "picked":
            return  # (its first click has picked the body)
        ask = self.win.picks
        if ask.asking and not (ask.takes("edge") and v.pick_edge(x, y) is not None):
            return  # (its first click has picked the face or body)
        add = add or ask.several
        mesh = self.win.doc.mesh
        body = None
        if mesh is not None:
            edge = v.pick_edge(x, y)
            if edge is not None:
                if not add:
                    self._clear_model_selection()
                v.sel_edges |= set(mesh.tangent_chain(edge))
                self.win.mark_dirty()
                self._update_regions()
                return
            else:
                face = v.pick_face(x, y)
                body = None if face is None else mesh.face_body[face]
        if body is None:
            self.on_click(x, y, Qt.LeftButton, mods)
            return
        if not add:
            self._clear_model_selection()
        v.sel_faces |= self._body_faces(body)
        self.win.mark_dirty()
        self._update_regions()

    def select_tangent_chain(self):
        """Add the edges joined to the selected ones without a corner."""
        mesh, v = self.win.doc.mesh, self.win.view
        if mesh is None:
            return
        for e in sorted(v.sel_edges):
            v.sel_edges |= set(mesh.tangent_chain(e))
        self._update_regions()

    def select_loop(self):
        """Add the loops the selected edges belong to, each round the face it bounds that faces the
        viewer most (or a selected face it bounds)."""
        mesh, v = self.win.doc.mesh, self.win.view
        if mesh is None:
            return
        for e in sorted(v.sel_edges):
            face = next((f for f in mesh.edge_faces(e) if f in v.sel_faces), None)
            v.sel_edges |= set(mesh.edge_loop(e, face, toward=v.camera.back))
        self._update_regions()

    def select_all(self):
        """Ctrl+A: every body in the model, or everything in the sketch."""
        self.win._settle_session()
        v = self.win.view
        if self.win.mode == "sketch":
            if self.win.tool != "select":
                self.win.set_tool("select")
            sk = self.win.sketch
            v.sketch_sel = ({("p", i) for i in range(len(sk.points))} | {("l", i) for i in range(len(sk.lines))}
                            | {("c", i) for i in range(len(sk.circles))} | {("a", i) for i in range(len(sk.arcs))}
                            | {("s", i) for i in range(len(sk.splines))}
                            | {("e", i) for i in range(len(sk.ellipses))})
        else:
            self._clear_model_selection()
            if self.win.doc.mesh is not None:
                v.sel_faces |= set(range(len(self.win.doc.mesh.faces)))
            self.win.mark_dirty()
        self._update_regions()

    def on_box_select(self, x0, y0, x1, y1, mods):
        """A selection box: everything entirely inside it. In the model that is the visible edges
        (added to the selection: Ctrl draws the box); in a sketch, points, lines and circles
        (Ctrl adds, otherwise they replace the selection)."""
        v = self.win.view
        w, h = v.width(), v.height()

        def inside(world) -> bool:
            q = v.camera.project(np.asarray(world, float).reshape(-1, 3), w, h)
            return bool(not np.isnan(q).any() and (q[:, 0] >= x0).all() and (q[:, 0] <= x1).all()
                        and (q[:, 1] >= y0).all() and (q[:, 1] <= y1).all())

        if self.win.mode == "sketch":
            sk = self.win.sketch
            pl = sk.plane
            to3 = lambda uv: pl.to3d(*uv)
            found = {("p", i) for i, p in enumerate(sk.points) if inside([to3(p)])}
            found |= {("l", i) for i, (a, b) in enumerate(sk.lines) if inside([to3(sk.points[a]), to3(sk.points[b])])}
            ring = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            for i, (c, r) in enumerate(sk.circles):
                u, vv = sk.points[c]
                if inside([to3((u + r * np.cos(t), vv + r * np.sin(t))) for t in ring]):
                    found.add(("c", i))
            found |= {("a", i) for i in range(len(sk.arcs)) if inside([to3(q) for q in sk.arc_polyline(i, 24)])}
            found |= {("s", i) for i in range(len(sk.splines)) if inside([to3(q) for q in sk.spline_polyline(i, 24)])}
            found |= {("e", i) for i in range(len(sk.ellipses)) if inside([to3(q) for q in sk.ellipse_polyline(i, 24)])}
            if not mods & Qt.ControlModifier:
                v.sketch_sel.clear()
            v.sketch_sel |= found
            self._update_regions()
            return
        mesh = self.win.doc.mesh
        if mesh is None:
            return
        for i, e in enumerate(mesh.edges):
            if inside(e.polyline) and self._edge_visible(e.mid):
                v.sel_edges.add(i)
        self._update_regions()

    def _edge_visible(self, mid) -> bool:
        """True unless a model face hides this point of an edge from the camera."""
        v = self.win.view
        s = v.camera.project(np.asarray(mid, float).reshape(1, 3), v.width(), v.height())[0]
        o, d = v.camera.ray(float(s[0]), float(s[1]), v.width(), v.height())
        t_hit = v.pick_face_hit(float(s[0]), float(s[1]))[1]
        return t_hit is None or t_hit >= float(np.dot(np.asarray(mid, float) - o, d)) - 1e-3 * v.camera.dist

    def _selection_text(self) -> str:
        """A short name for what is selected ("Flat face", "3 edges", "Body 2", "2 lines, 1 circle"), or ""."""
        v = self.win.view

        def count(n, one, many=None):
            return f"{n} {one if n == 1 else many or one + 's'}"

        if self.win.mode == "sketch":
            kinds = [k for k, _ in v.sketch_sel]
            names = [("p", "point"), ("l", "line"), ("c", "circle"), ("a", "arc"), ("s", "spline"), ("e", "ellipse"),
                     ("t", "text"), ("i", "image")]
            if len(kinds) == 1:
                return dict(names)[kinds[0]].capitalize()
            return ", ".join(count(kinds.count(k), name) for k, name in names if kinds.count(k))
        if v.sel_plane is not None:
            name = v.plane_name(v.sel_plane)
            return name if self.win.plane_step(v.sel_plane) is not None else f"{name} plane"
        mesh = self.win.doc.mesh
        parts = []
        if v.sel_verts and mesh is not None:
            parts.append("Point" if len(v.sel_verts) == 1 else count(len(v.sel_verts), "point"))
        if v.sel_faces and mesh is not None:
            faces = {f for f in v.sel_faces if 0 <= f < len(mesh.faces)}
            bodies = self._selected_bodies()
            if bodies:
                return f"Body {bodies[0] + 1}" if len(bodies) == 1 else f"{len(bodies)} bodies"
            if len(faces) == 1:
                parts.append("Flat face" if mesh.faces[next(iter(faces))].normal is not None else "Curved face")
            else:
                parts.append(count(len(faces), "face"))
        if v.sel_edges and mesh is not None:
            edges = [e for e in v.sel_edges if 0 <= e < len(mesh.edges)]
            owner = self._edge_owner(edges[0]) if len(edges) == 1 else None
            if owner is not None:
                parts.append(f"{self.win.doc.features[owner].kind.title()} edge")
            elif len(edges) == 1 and not parts:  # (after a point: "Point, 1 edge")
                parts.append("Edge")
            else:
                parts.append(count(len(edges), "edge"))
        if parts:
            text = ", ".join(parts)
            return text[0].upper() + text[1:]
        feats = self.win.doc.features
        if 0 <= self.win.region_sketch < len(feats) and feats[self.win.region_sketch].kind == "sketch":
            n = len(feats[self.win.region_sketch].sketch.selected_regions())
            if n:
                return f"{'Region' if n == 1 else f'{n} regions'} of {feats[self.win.region_sketch].name}"
        return ""

    def _measurements(self) -> list[str]:
        """Measurements of the model selection (lengths, Ø, areas, volume, distance, angle), or []."""
        v, mesh = self.win.view, self.win.doc.mesh
        if self.win.mode == "sketch":
            return sketch_measure.measure(self.win.sketch, v.sketch_sel, self.win.unit) if self.win.sketch is not None else []
        if (self.win.mode != "model" or mesh is None or v.sel_plane is not None
                or not (v.sel_faces or v.sel_edges or v.sel_verts)):
            return []
        bodies = self._selected_bodies()
        try:
            if bodies:
                solids, looks = self.win.doc.part.solids(), self.win.doc.body_looks()
                picked = [b for b in bodies if b < len(solids)]
                return measure.bodies([solids[b] for b in picked], self.win.unit,
                                      [mass.density(looks.get(b), self.win.doc.materials) for b in picked])
            faces = [mesh._face_shapes[f] for f in sorted(v.sel_faces) if 0 <= f < len(mesh._face_shapes)]
            edges = [mesh._edge_shapes[e] for e in sorted(v.sel_edges) if 0 <= e < len(mesh._edge_shapes)]
            verts = [mesh._vertex_shapes[k] for k in sorted(v.sel_verts) if 0 <= k < len(mesh._vertex_shapes)]
            return measure.selection(faces, edges, None, self.win.unit, verts)
        except Exception:  # a measurement never gets in the way of selecting
            return []

    def _refresh_tag(self):
        text = self._selection_text()
        sizes = self._measurements()
        if text and sizes:
            text = f"{text} — {' · '.join(sizes)}"
        self.win.sel_tag.setText(text)
        self.win.sel_tag.adjustSize()
        self._place_tag()
        tool = getattr(self.win, "mass_tool", None)  # (⚖ Mass follows the selection and the model)
        if tool is not None and tool.dialog is not None and tool.dialog.isVisible():
            tool.refresh()

    def _place_tag(self):
        t = self.win.sel_tag
        if not t.text():
            t.hide()
            return
        t.move(max((self.win.view.width() - t.width()) // 2, 4), 10)
        t.show()
        t.raise_()

    # -- right-click
    def step_back(self, x, y) -> str:
        """Right-click (without dragging): undo the last step of what is in progress, or offer tools.

        In order: an open settings-bar tool is cancelled; in a sketch a half-drawn shape (or a
        mirror pick) is dropped, then the drawing tool is left. With something selected, or
        something under the pointer (which is then selected), its tools open at the pointer.
        Otherwise right-click leaves the sketch. Returns what it did, for tests."""
        if self.win._session is not None:
            self.win._cancel_session()
            return "cancel tool"
        if self.win.picks.asking:
            self.win.picks.close_card()
            return "cancel tool"
        if self.win.mode == "sketch":
            if self.win.pending is not None or self.win.mirror_tool.picking:
                self.win.cancel()
                return "drop step"
            if self.win.tool != "select":
                self.win.set_tool("select")
                return "leave tool"
        self._select_under(x, y)
        if self._open_selection_menu(x, y):
            return "menu"
        if self.win.mode == "sketch":
            self.win.finish_sketch()
            return "exit sketch"
        return "nothing"

    def _select_under(self, x, y):
        """Select what is under the pointer, unless it is already part of the selection."""
        v = self.win.view
        if self.win.mode == "sketch":
            hit = v.pick_sketch(x, y)
            if hit is not None and hit not in v.sketch_sel:
                v.sketch_sel.clear()
                v.sketch_sel.add(hit)
                self._update_regions()
            return
        edge = v.pick_edge(x, y)
        if edge is not None:
            if edge not in v.sel_edges:
                self.on_click(x, y, Qt.LeftButton, Qt.NoModifier)
            return
        hit = self._pick_region(x, y)
        if hit is not None:
            i, r, _ = hit
            if r not in self.win.doc.features[i].sketch.selected_regions():
                self.on_click(x, y, Qt.LeftButton, Qt.NoModifier)
            return
        face = v.pick_face(x, y)
        if face is not None and face not in v.sel_faces:
            self.on_click(x, y, Qt.LeftButton, Qt.NoModifier)
            return
        plane = v.pick_plane(x, y) if face is None else None
        if plane is not None and plane != v.sel_plane:
            self.on_click(x, y, Qt.LeftButton, Qt.NoModifier)

    def _open_selection_menu(self, x, y) -> bool:
        """Pop up the selection's tools (the quick buttons' list) at view point (x, y)."""
        spec = self._quick_spec()
        if spec is None:
            return False
        _, _, primary, more, delete = spec
        menu = QMenu(self.win.view)
        for group in (primary, more, [delete] if delete is not None else []):
            if group and menu.actions():
                menu.addSeparator()
            for label, slot, tip in group:
                if label == "🗑":
                    label = "🗑 Delete"
                name = icons.for_action(label)
                a = menu.addAction(icons.icon(name), icons.label(label)) if name else menu.addAction(label)
                a.setData(label)
                a.setToolTip(tip)
                a.triggered.connect(lambda _=False, s=slot: s())
        self.win.selection_menu = menu
        menu.popup(self.win.view.mapToGlobal(QPoint(int(x), int(y))))
        return True

    def _feature_for_edge(self, edge):
        if edge is None or self.win.doc.mesh is None or not (0 <= edge < len(self.win.doc.mesh.edges)):
            return None
        mid = np.asarray(self.win.doc.mesh.edges[edge].mid, float)
        for i, f in enumerate(self.win.doc.features):
            if f.kind not in ("fillet", "chamfer"):
                continue
            for m in f.edges:
                if np.linalg.norm(np.asarray(m, float) - mid) < 1e-3:
                    return i
        return None

    def on_hover(self, x, y):
        if self.win.mode == "sketch":
            if self.win.tool != "select":
                self.win.sketcher.update_preview(x, y)
                return
            uv = self.win.view.sketch_uv(x, y)
            self.sketch_under = self.win.view.pick_sketch(x, y)
            near = self.sketch_under is not None
            r = None if uv is None or near else self.win.sketch.region_at(*uv)
            region = None if r is None else (self.win.sketch_index, r)
            if region != self.win.hover_region:
                self.win.hover_region = region
                self._update_regions()
            return
        ask = self.win.picks  # (only what a waiting tool can use lights up)
        vertex, edge = self._corner_or_edge(x, y)
        near = vertex is not None or edge is not None
        hit = None if near or ask.asking else self._pick_region(x, y)
        region = None if hit is None else hit[:2]
        face = None if near or hit is not None else self.win.view.pick_face(x, y)
        plane = None if near or hit is not None or face is not None else self.win.view.pick_plane(x, y)
        if not (ask.takes("face") or ask.takes("body")):
            face = None
        if not ask.takes("plane"):
            plane = None
        if plane != self.win.view.hover_plane:
            self.win.view.hover_plane = plane
            self.win.view.update()
        if vertex != self.win.view.hover_vertex:
            self.win.view.hover_vertex = vertex
            self.win.view.update()
        if (edge, face) != (self.win.view.hover_edge, self.win.view.hover_face) or region != self.win.hover_region:
            self.win.view.hover_edge, self.win.view.hover_face = edge, face
            self.win.hover_region = region
            self._update_regions()
