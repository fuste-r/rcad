"""rCad's icons: one set of line drawings on a 24 × 24 grid, drawn in the theme's text colour with an
accent colour for what a tool makes or changes, so they look the same on every system (unlike the
emoji the tools' names start with). `icon(name)` is a QIcon; `for_action(text)` finds a tool's icon
from its name ("⇈ Extrude" → extrude); `label(text)` is its name without the emoji."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

FG, ACC = "#2b2f36", "#2f7fd8"  # light theme; dark: set_colours
_colours = {"fg": FG, "acc": ACC}

# each icon: SVG elements (stroke F: the text colour, A: the accent; fill likewise)
_S = 'fill="none" stroke="F" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
_A = 'fill="none" stroke="A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'
_AF = 'fill="A" fill-opacity="0.28" stroke="A" stroke-width="1.6" stroke-linejoin="round"'
_FF = 'fill="F" stroke="none"'
_AFS = 'fill="A" stroke="none"'


def _p(d, style=_S):
    return f'<path d="{d}" {style}/>'


def _c(cx, cy, r, style=_S):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" {style}/>'


ARROW_UP = "M12 3v9M8.5 6.5 12 3l3.5 3.5"
BOX = "M4 14l8 4 8-4M4 14V9l8-4 8 4v5M12 18v-5M4 9l8 4 8-4"  # (an open box, three-quarter view)

ICONS: dict[str, str] = {
    # files and the top bar
    "new": _p("M6 3h8l4 4v14H6z") + _p("M14 3v4h4") + _p("M12 11v6M9 14h6", _A),
    "open": _p("M3 7V5h6l2 2h9v3") + _p("M3 19l3-9h16l-3 9z") + _p("M3 7v12", _S),
    "save": _p("M5 4h11l3 3v13H5z") + _p("M8 4v5h7V4") + _p("M8 20v-6h8v6", _A),
    "save_as": _p("M4 4h10l3 3v6") + _p("M4 4v15h7") + _p("M7 4v4h6V4") + _p("M14 20l6-6 2 2-6 6h-2z", _A),
    "import": _p("M5 14v6h14v-6") + _p("M12 3v12M8 11l4 4 4-4", _A),
    "export": _p("M5 14v6h14v-6") + _p("M12 15V3M8 7l4-4 4 4", _A),
    "drawing": _p("M3 5h18v14H3z") + _p("M13 15h7v4h-7z") + _p("M6 8h5v5H6z", _A),
    "report": _p("M8 9a4 4 0 0 1 8 0v6a4 4 0 0 1-8 0z") + _p("M9 6 7 3M15 6l2-3M8 12H3M21 12h-5M8 16l-4 3M16 16l4 3", _A),
    "about": _c(12, 12, 9) + _p("M12 11v6", _A) + _c(12, 7.6, 0.6, _AFS),
    "undo": _p("M9 7 4 12l5 5") + _p("M4 12h10a5 5 0 0 1 5 5", _A),
    "redo": _p("M15 7l5 5-5 5") + _p("M20 12H10a5 5 0 0 0-5 5", _A),
    "variables": _p("M7 4c-2 0-2 2-2 4s-1 4-2 4c1 0 2 2 2 4s0 4 2 4") + _p("M17 4c2 0 2 2 2 4s1 4 2 4c-1 0-2 2-2 4s0 4-2 4")
                 + _p("M9 9l6 6M15 9l-6 6", _A),
    "variants": _p("M4 6h7M4 12h7M4 18h7") + _c(17, 6, 2, _A) + _c(17, 12, 2) + _c(17, 18, 2),
    "mouse": _p("M8 9a4 4 0 0 1 8 0v6a4 4 0 0 1-8 0z") + _p("M12 5v4", _A),
    "theme": _c(12, 12, 8) + _p("M12 4a8 8 0 0 1 0 16z", _AF),
    "menu": _p("M4 7h16M4 12h16M4 17h16"),
    # turning the view
    "turn_left": _p("M15 5l-7 7 7 7"), "turn_right": _p("M9 5l7 7-7 7"), "turn_up": _p("M5 15l7-7 7 7"),
    "turn_down": _p("M5 9l7 7 7-7"),
    "roll_left": _p("M5.5 9A7.5 7.5 0 1 1 5 14") + _p("M5 4v5h5", _A),
    "roll_right": _p("M18.5 9A7.5 7.5 0 1 0 19 14") + _p("M19 4v5h-5", _A),
    # sketching on a plane
    "sketch_xy": _p("M3 15l9-5 9 5-9 5z") + _p("M10 14l6-9 2 1-6 9-2.5 1z", _A),
    "sketch_xz": _p("M5 4h12v14H5z") + _p("M11 15l6-9 2 1-6 9-2.5 1z", _A),
    "sketch_yz": _p("M7 3l10 4v14L7 17z") + _p("M10 15l6-9 2 1-6 9-2.5 1z", _A),
    "sketch_face": _p(BOX) + _p("M14 12l5-7 2 1.2-5 7-2.3.8z", _A),
    "sketch_plane": _p("M3 15l9-5 9 5-9 5z", 'fill="none" stroke="F" stroke-width="1.6" stroke-dasharray="2.5 2"')
                    + _p("M10 14l6-9 2 1-6 9-2.5 1z", _A),
    # making solids
    "extrude_cut": _p("M3 11v7l9 4 9-4v-7l-5-2.2M8 8.8 3 11l9 4 9-4", _AF) + _p("M12 2v9M8.5 8 12 11.5 15.5 8", _A),
    "extrude": _p("M4 17l8 4 8-4-8-4z") + _p("M4 17v-6l8-4 8 4v6M12 7v6", _AF) + _p("M12 2v5", _A),
    "revolve": _p("M12 3v18", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2 2"')
               + _p("M12 6h4v12h-4", _AF) + _p("M5 9a7 3 0 1 0 2-1.8M7 5.6 7 8 4.6 8.4", _S),
    "sweep": _p("M4 19c4 0 4-12 8-12s5 7 8 7", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2 2"')
             + _c(5, 18, 2.5, _AF) + _c(19, 14, 2.5, _AF),
    "loft": f'<ellipse cx="12" cy="18" rx="8" ry="3" {_S}/>' + _p("M8 3h8v4H8z") + _p("M4 18 8 7M20 18 16 7", _A),
    "sheet": _p("M3 15l9-5 9 5-9 5z") + _p("M3 15v1.5l9 5 9-5V15", _AF),
    "flange": _p("M2 20h12a5 5 0 0 0 5-5V3M2 17h12a2 2 0 0 0 2-2V3") + _p("M16 3h3M14 17a2 2 0 0 0 2-2V3M14 20a5 5 0 0 0 5-5V3", _A),
    "flat": _p("M5 3h10l4 4v14H5z") + _p("M8 12h8M8 16h8", 'fill="none" stroke="A" stroke-width="1.6" stroke-dasharray="2 1.6"'),
    # changing the model
    "pushpull": _p(BOX) + _p("M12 13V2M9 5l3-3 3 3", _A) + _p("M12 13l8-4", _A),
    "mute_lines": _p("M4 7l8-4 8 4v10l-8 4-8-4z") + '<path d="M4 7l8 4 8-4M12 11v10" stroke-dasharray="1.5 3" ' + _A + "/>",
    "hole": _p(BOX) + f'<ellipse cx="12" cy="11.5" rx="3" ry="1.6" {_AF}/>' + _p("M9 11.5v4M15 11.5v4", _A),
    "shell": _p("M4 15l8 4 8-4V9l-8-4-8 4z") + _p("M7 10.5l5-2.5 5 2.5v3.5l-5 2.5-5-2.5z", _AF),
    "pattern": _p("M3 3h7v7H3z", _AF) + _p("M14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"),
    "mirror_step": _p("M12 2v20", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2.5 2"')
                   + _p("M4 7h5v10H4z", _AF) + _p("M15 7h5v10h-5z"),
    "thicken": _p("M3 14l9-5 9 5-9 5z") + _p("M3 14v3l9 5 9-5v-3", _AF) + _p("M12 9V2M9.5 4.5 12 2l2.5 2.5", _A),
    "thread": _p("M8 3h8M8 21h8") + _p("M8 5l8 2M8 9l8 2M8 13l8 2M8 17l8 2", _A) + _p("M8 3v18M16 3v18"),
    "delete_face": _p(BOX) + _p("M15 3l6 6M21 3l-6 6", _A),
    "tilt": _p("M3 18h18") + _p("M5 18 18 8l2 2.5L8 18", _AF) + _p("M14 18a5 5 0 0 0-1.5-3.5", _S),
    "flush": _p("M3 7h18", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2.5 2"') + _p("M4 7h7v12H4z")
             + _p("M14 11h6v8h-6z", _AF) + _p("M17 10V7", _A),
    "slide": _p("M3 19h18") + _p("M8 19v-8h7v8", _AF) + _p("M4 7h15M16 4l3 3-3 3", _A),
    "curve": _p("M3 19h18M3 19v-6M21 19v-6") + _p("M3 13c3-6 15-6 18 0", _A),
    "offset_face": _p(BOX) + _p("M4 9l8-4 8 4-8 4z", 'fill="none" stroke="A" stroke-width="1.6" stroke-dasharray="2.5 2"')
                   + _p("M12 4V1", _A),
    "fillet": _p("M4 20V10a6 6 0 0 1 6-6h10") + _p("M4 10a6 6 0 0 1 6-6", _A) + _p("M4 20h16", _S),
    "chamfer": _p("M4 20V10l6-6h10") + _p("M4 10l6-6", _A) + _p("M4 20h16", _S),
    "move": _p("M12 3v18M3 12h18") + _p("M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3", _A),
    "mirror_body": _p("M12 2v20", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2.5 2"')
                   + _p("M9 6 3 18h6z") + _p("M15 6l6 12h-6z", _AF),
    "split": _p("M4 8h16v10H4z") + _p("M14 4l-4 18", _A),
    "combine": _c(9, 12, 6) + _c(15, 12, 6, _AF),
    "union": _p("M9 6a6 6 0 1 0 3 11.2A6 6 0 1 0 12 6.8 6 6 0 0 0 9 6z", _AF),
    "subtract": _p("M12 6.8A6 6 0 1 0 12 17.2 6 6 0 0 1 12 6.8z", _AF) + _c(15, 12, 6),
    "intersect": _c(9, 12, 6) + _c(15, 12, 6) + _p("M12 6.8a6 6 0 0 1 0 10.4 6 6 0 0 1 0-10.4z", _AF),
    "scale": _p("M4 20V10h10v10z") + _p("M4 10 4 4h16v16h-6", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2 2"')
             + _p("M11 13l8-8M14 5h5v5", _A),
    "ok": _p("M5 12.5l4.5 4.5L19 7", _A),
    "cancel": _p("M6 6l12 12M18 6 6 18"),
    "normal": _p("M4 20 20 4") + _c(4, 20, 1.6, _AFS) + _c(20, 4, 1.6, _AFS),
    "add": _p("M12 5v14M5 12h14", _A),
    "cut": _c(6, 17, 3) + _c(18, 17, 3) + _p("M8 15 17 4M16 15 7 4", _A),
    "new_body": _p(BOX) + _p("M17 3v6M14 6h6", _A),
    "copy": _p("M8 8h12v12H8z") + _p("M4 16V4h12", _A),
    "play": _p("M7 4v16l13-8z", _AF),
    "library": _p("M7 3h10l2 4-2 4H7L5 7z", _AF) + _p("M9 11v9l3 1.5 3-1.5v-9") + _p("M9 14l6-1.5M9 17l6-1.5"),
    "settings": _c(12, 12, 3, _A) + _p("M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1 7 17M17 7l2.1-2.1")
                + _c(12, 12, 6.5),
    "script": _p("M5 3h10l4 4v14H5z") + _p("M10 10l-3 3 3 3M14 10l3 3-3 3", _A),
    "pause": _p("M7 5h3v14H7zM14 5h3v14h-3z", _AF),
    "flip": _p("M12 3v18", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2 2"')
            + _p("M9 7 4 12l5 5V7z") + _p("M15 7l5 5-5 5V7z", _AF),
    "delete": _p("M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13") + _p("M10 11v6M14 11v6", _A),
    # construction
    "plane": _p("M3 15l9-6 9 6-9 6z", _AF) + _p("M12 15V3", _S),
    "axis": _p("M4 20 20 4", _A) + _p("M17 4h3v3") + _c(12, 12, 2),
    # assemblies
    "component": _p(BOX) + _p("M17 2v6M14 5h6", _A),
    "joint": _c(12, 12, 3.2, _AF) + _p("M12 3v2.5M12 18.5V21M3 12h2.5M18.5 12H21M5.6 5.6l1.8 1.8M16.6 16.6l1.8 1.8M5.6 18.4l1.8-1.8M16.6 7.4l1.8-1.8"),
    "mate": _p("M3 4h18v6H3z") + _p("M6 14h12v6H6z", _AF) + _p("M12 10v4", _A),
    "drive": _c(12, 12, 9) + _p("M10 8.5v7l6-3.5z", 'fill="A" stroke="A" stroke-width="1.4" stroke-linejoin="round"'),
    "update": _p("M20 11a8 8 0 0 0-14.6-4.5M4 13a8 8 0 0 0 14.6 4.5") + _p("M5 3v4h4M19 21v-4h-4", _A),
    "interference": _p("M3 6h11v11H3z") + _p("M10 10h11v11H10z") + _p("M10 10h4v7h-4z", _AF),
    "mass": _p("M6 9h12l2 11H4z") + _c(12, 6, 2.5) + _p("M9 15h6", _A),
    "explode": _p("M9 9h6v6H9z", _AF) + _p("M7 7 3 3M17 7l4-4M7 17l-4 4M17 17l4 4", _A),
    # looking and checking
    "search": _c(10.5, 10.5, 6, _A) + _p("M15 15l5.5 5.5"),
    "fit": _p("M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5") + _p("M8 9h8v6H8z", _AF),
    "section": _p(BOX) + _p("M2 12h20", 'fill="none" stroke="A" stroke-width="1.8" stroke-dasharray="3 2"'),
    "console": _p("M3 5h18v14H3z") + _p("M7 10l3 2-3 2M12 15h5", _A),
    "keys": _p("M2 7h20v11H2z") + _p("M5 10h1M8 10h1M11 10h1M14 10h1M17 10h1M7 14h10", _A),
    "tutorial": _p("M2 9l10-5 10 5-10 5z") + _p("M6 11v5c3 2 9 2 12 0v-5", _A) + _p("M22 9v6"),
    "shaded_edges": _p(BOX, 'fill="F" fill-opacity="0.18" stroke="F" stroke-width="1.6" stroke-linejoin="round"'),
    "shaded": _p("M4 14l8 4 8-4V9l-8-4-8 4z", _AF),
    "hidden_lines": _p("M4 14l8 4 8-4M4 14V9l8-4 8 4v5M12 18v-5M4 9l8 4 8-4") + _p("M4 14l8-4 8 4M12 10V5", 'fill="none" stroke="F" stroke-width="1.2" stroke-dasharray="1.8 1.6"'),
    "wireframe": _p(BOX) + _p("M4 14l8-4 8 4M12 10V5", _S),
    "rendered": _p("M4 14l8 4 8-4V9l-8-4-8 4z", _AF) + _c(18, 4, 1.6, _AFS) + _p("M3 21h18", _S),
    "smooth": _c(12, 12, 8, _AF),
    "var_tags": _p("M3 12l5-6h12v12H8z") + _p("M11 10l4 4M15 10l-4 4", _A),
    "save_image": _p("M3 7h4l2-3h6l2 3h4v12H3z") + _c(12, 13, 3.5, _A),
    "draft": _p("M4 20h16") + _p("M7 20 9 6h6l2 14", _AF) + _p("M12 3v4M10 5l2-2 2 2", _A),
    "thickness": _p("M4 4h16v16H4z") + _p("M8 8h8v8H8z") + _p("M4 12h4", _A) + _p("M5.5 10.5 4 12l1.5 1.5M6.5 10.5 8 12l-1.5 1.5", _A),
    "clearance": _p("M3 4h6v16H3zM15 4h6v16h-6z", _AF) + _p("M10 12h4", _A) + _p("M11 10.5 9.5 12l1.5 1.5M13 10.5l1.5 1.5-1.5 1.5", _A),
    "overhang": _p("M4 20h16") + _p("M9 20V12h10v3H12v5", _AF) + _p("M14 15v3M17 15v3", 'fill="none" stroke="A" stroke-width="1.4" stroke-dasharray="1.5 1.5"'),
    "styles": _p("M4 14l8 4 8-4V9l-8-4-8 4z", 'fill="F" fill-opacity="0.18" stroke="F" stroke-width="1.6"') + _p("M12 13v5M4 9l8 4 8-4", _A),
    # drawing in a sketch
    "select": _p("M5 3l14 8-6 1.5L10 19z", _AF),
    "line": _p("M5 19 19 5", _A) + _c(5, 19, 1.6, _FF) + _c(19, 5, 1.6, _FF),
    "rect": _p("M4 6h16v12H4z", _A) + _c(4, 6, 1.4, _FF) + _c(20, 18, 1.4, _FF),
    "circle": _c(12, 12, 8, _A) + _c(12, 12, 1.2, _FF),
    "polygon": _p("M12 3l8 5v8l-8 5-8-5V8z", _A),
    "arc": _p("M4 18A9 9 0 0 1 20 18", _A) + _c(12, 18, 1.2, _FF),
    "tarc": _p("M3 18h8") + _p("M11 18a6 6 0 0 0 9-5", _A),
    "spline": _p("M3 18c4-14 8 4 10-4s5-6 8-7", _A) + _c(3, 18, 1.3, _FF) + _c(13, 14, 1.3, _FF) + _c(21, 7, 1.3, _FF),
    "ellipse": f'<ellipse cx="12" cy="12" rx="9" ry="5.5" {_A}/>' + _c(12, 12, 1.2, _FF),
    "freehand": _p("M3 17c3-6 5 2 7-3s4-6 6-2 3 4 5 1", _A),
    "text": _p("M5 5h14M12 5v14M9 19h6", _A),
    "rib": _p("M4 4v16h16v-4H8V4z") + _p("M8 8l8 8H8z", _AF),
    "lettering": _p("M3 19h18v-4H3z") + _p("M7 13l3-8 3 8M8.2 10h3.6M15 13V6h2.5a1.7 1.7 0 0 1 0 3.5H15h3a1.8 1.8 0 0 1 0 3.5h-3", _A),
    "sk_fillet": _p("M5 20V11a6 6 0 0 1 6-6h9", _S) + _p("M5 11a6 6 0 0 1 6-6", _A),
    "sk_chamfer": _p("M5 20v-9l6-6h9", _S) + _p("M5 11l6-6", _A),
    "trim": _c(6, 7, 2.5) + _c(6, 17, 2.5) + _p("M8 8.5 20 17M8 15.5 20 7", _A),
    "split_curve": _p("M3 12h7M14 12h7") + _p("M12 5v14", 'fill="none" stroke="A" stroke-width="1.8" stroke-dasharray="2 2"'),
    "project": _p(BOX) + _p("M2 21h20", _A) + _p("M12 18v3", 'fill="none" stroke="A" stroke-width="1.4" stroke-dasharray="1.5 1.5"'),
    # constraints
    "horizontal": _p("M3 12h18", _A) + _p("M6 9v6M18 9v6"),
    "vertical": _p("M12 3v18", _A) + _p("M9 6h6M9 18h6"),
    "coincident": _p("M4 20 12 12l8-8") + _c(12, 12, 2.6, _AF),
    "parallel": _p("M4 16 14 4M10 20 20 8", _A),
    "perpendicular": _p("M4 20h16M8 20V4", _A) + _p("M8 16h4v4", _S),
    "equal": _p("M5 9h14M5 15h14", _A),
    "equal_radius": _c(8, 12, 4) + _c(16, 12, 4) + _p("M8 12h4M16 12h4", _A),
    "tangent": _c(10, 13, 6) + _p("M3 7h18", _A),
    "concentric": _c(12, 12, 8) + _c(12, 12, 4, _A),
    "distance": _p("M4 12h16M4 8v8M20 8v8", _A) + _p("M7 10l-3 2 3 2M17 10l3 2-3 2", _S),
    "spacing": _p("M3 5v14M21 5v14") + _p("M3 12h18", _A),
    "diameter": _c(12, 12, 8) + _p("M6.3 17.7 17.7 6.3", _A),
    "radius": _c(12, 12, 8) + _p("M12 12l6-5", _A) + _c(12, 12, 1.2, _FF),
    "angle": _p("M4 20h16M4 20 16 6") + _p("M11 20a7 7 0 0 0-2.5-5.5", _A),
    "expression": _p("M5 7h6M8 4v6M5 17h6M14 5l5 5M19 5l-5 5M14 17h6", _A),
    "symmetry": _p("M12 3v18", 'fill="none" stroke="F" stroke-width="1.4" stroke-dasharray="2.5 2"') + _c(6, 12, 2, _AF) + _c(18, 12, 2, _AF),
    "fixed": _p("M12 4v10") + _c(12, 16, 3, _AF) + _p("M5 21h14M7 21l2-2M11 21l2-2M15 21l2-2"),
    "point_on_line": _p("M4 18 20 6") + _c(12, 12, 2.6, _AF),
    "marks": _p("M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z") + _c(12, 12, 3, _A),
    "construction": _p("M4 20 20 4", 'fill="none" stroke="A" stroke-width="1.8" stroke-dasharray="3 2.4"'),
    "model_snap": _p(BOX) + _c(12, 13, 3, _AF),
    "offset": _p("M4 18V8h10", _S) + _p("M8 18v-6h10", _A),
    "move_sk": _p("M12 3v18M3 12h18") + _p("M9 6l3-3 3 3M18 9l3 3-3 3", _A) + _c(12, 12, 2.5, _AF),
    "pattern_sk": _c(6, 6, 2.5, _AF) + _c(18, 6, 2.5) + _c(6, 18, 2.5) + _c(18, 18, 2.5),
    "ref_image": _p("M3 5h18v14H3z") + _p("M3 16l5-5 4 4 3-3 6 6", _A) + _c(16, 9, 1.5),
    "import_drawing": _p("M4 4h11l5 5v11H4z") + _p("M8 15l3-4 2 2 3-3", _A),
    "delete_constraint": _p("M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13") + _p("M9.5 13h5", _A),
    "exit_sketch": _c(12, 12, 9, _AF) + _p("M8 12.5l3 3 5-6", 'fill="none" stroke="F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'),
    # step kinds in the history
    "step_sketch": _p("M3 15l9-5 9 5-9 5z") + _p("M10 14l6-9 2 1-6 9-2.5 1z", _A),
    "step_other": _p(BOX),
    "folder": _p("M3 6h6l2 2h10v11H3z"),
    "warning": _p("M12 3 2 20h20z") + _p("M12 9v5", _A) + _c(12, 17, 0.8, _AFS),
}

# a tool's name (as its action shows it) → its icon; the emoji keep model and sketch tools apart
BY_TEXT = {
    "⟳ Sweep": "interference", "▶ Play": "play", "⌨ Script step…": "script",
    "🔩 Standard part…": "library", "⚙ Settings…": "settings", "⏸ Stop": "pause",
    "✏️ On XY (floor)": "sketch_xy", "✏️ On XZ (front)": "sketch_xz", "✏️ On YZ (side)": "sketch_yz",
    "✏️ Sketch": "sketch_face", "✏️ On selected face": "sketch_face", "✏️ Sketch on plane": "sketch_plane",
    "⇈ Extrude": "extrude", "⇊ Cut": "extrude_cut", "⇅ Flip": "flip", "⟳ Revolve": "revolve", "↝ Sweep": "sweep", "⌁ Loft": "loft",
    "▭ Sheet metal": "sheet", "⊓ Flange": "flange", "📄 Flat pattern…": "flat",
    "↕️ Push/Pull": "pushpull", "⊚ Hole": "hole", "◫ Shell": "shell", "▦ Pattern": "pattern",
    "⇋ Mirror step": "mirror_step", "⇡ Thicken": "thicken", "🔩 Thread": "thread", "⌫ Delete face": "delete_face",
    "⟀ Tilt face": "tilt", "⇶ Flush face": "flush", "⇆ Slide face": "slide", "◠ Curve face": "curve",
    "⇱ Offset face": "offset_face", "◐ Fillet": "fillet", "◺ Chamfer": "chamfer", "✥ Move body": "move",
    "⇋ Mirror body": "mirror_body", "⫽ Split body": "split", "⊕ Combine bodies": "combine",
    "🗑 Delete feature": "delete", "▱ Plane": "plane", "⟋ Axis": "axis", "⊕ Component…": "component",
    "⚙ Joint": "joint", "⧉ Mate": "mate", "▶ Drive": "drive", "⟳ Update components": "update",
    "⚠ Interference": "interference", "⚖ Mass": "mass", "💥 Explode": "explode", "⛶ Fit": "fit",
    "◧ Section": "section", "🐍 Console": "console", "⌨ Keys": "keys", "🔍 Find a tool": "search", "🎓 Tutorial": "tutorial", "🎓 Tutorials…": "tutorial",
    "Shaded with edges": "shaded_edges", "Shaded": "shaded", "Hidden lines (edges behind dashed)": "hidden_lines",
    "Wireframe": "wireframe", "Rendered (materials, lights and a shadow)": "rendered", "Smooth shading": "smooth",
    "Mute flat lines": "mute_lines", "Mute lines": "mute_lines", "Show all lines": "shaded_edges", "Show lines": "shaded_edges",
    "Variable tags": "var_tags", "📷 Save image…": "save_image", "📐 Draft analysis…": "draft",
    "🖨 Overhang analysis…": "overhang", "▥ Wall thickness…": "thickness", "↔ Clearance…": "clearance",
    "⌖ Select": "select", "╱ Line": "line", "⬜ Rectangle": "rect", "◯ Circle": "circle", "⬡ Polygon": "polygon",
    "◠ Arc": "arc", "◡ Tangent arc": "tarc", "⌒ Spline": "spline", "⬭ Ellipse": "ellipse", "✎ Freehand": "freehand",
    "𝐓 Text": "text", "◜ Fillet": "sk_fillet", "◸ Chamfer": "sk_chamfer", "✂ Trim": "trim", "⋮ Split": "split_curve",
    "⬚ Project": "project", "⇋ Mirror": "symmetry", "Horizontal": "horizontal", "Vertical": "vertical", "Coincident": "coincident",
    "Parallel": "parallel", "Perpendicular": "perpendicular", "Equal": "equal", "Equal radius": "equal_radius",
    "Tangent": "tangent", "Concentric": "concentric", "Distance": "distance", "Spacing": "spacing",
    "Diameter": "diameter", "Radius": "radius", "Angle": "angle", "Expression": "expression", "Symmetry": "symmetry",
    "Fixed": "fixed", "Point on line": "point_on_line", "👁 Show constraint marks": "marks", "👁 Hide": "marks",
    "┄ Construction (Q)": "construction", "⌗ Snap to model": "model_snap", "⧉ Offset": "offset", "✥ Move / rotate / scale (M)": "move_sk",
    "⁂ Pattern (Shift+P)": "pattern_sk", "🖼 Reference image… (I)": "ref_image", "📥 Import drawing…": "import_drawing",
    "⟋ Rib": "rib", "𝐀 Lettering": "lettering",
    "🗑": "delete", "🗑 Delete selection": "delete", "🗑 Delete constraint": "delete_constraint", "✓ Exit sketch": "exit_sketch",
}

# the history's steps (Feature.kind) → icons
BY_KIND = {
    "sketch": "step_sketch", "extrude": "extrude", "revolve": "revolve", "sweep": "sweep", "loft": "loft",
    "pushpull": "pushpull", "fillet": "fillet", "chamfer": "chamfer", "move": "move", "mirror": "mirror_step",
    "split": "split", "combine": "combine", "hole": "hole", "shell": "shell", "thicken": "thicken",
    "offset_face": "offset_face", "thread": "thread", "delete_face": "delete_face", "pattern": "pattern",
    "plane": "plane", "axis": "axis", "import": "import", "tilt_face": "tilt", "flush_face": "flush",
    "slide_face": "slide", "curve_face": "curve", "component": "component", "joint": "joint", "sheet": "sheet",
    "script": "script", "rib": "rib", "lettering": "lettering",
}


SHORT = {"Hidden lines (edges behind dashed)": "Hidden lines", "Rendered (materials, lights and a shadow)": "Rendered",
         "Move / rotate / scale (M)": "Move", "Show constraint marks": "Marks", "Update components": "Update",
         "Sketch on plane": "Sketch on it", "On selected face": "On a face"}


def for_step(f) -> str:
    """The icon of a step of the history (an extrude that cuts has Cut's)."""
    if f.kind == "extrude" and not f.new_body and (f.resolved_cut if f.auto else f.cut):
        return "extrude_cut"
    return BY_KIND.get(f.kind, "step_other")


def label(text: str) -> str:
    """A tool's name without the symbol it starts with (and without a key in brackets): "⇈ Extrude" →
    "Extrude", "┄ Construction (Q)" → "Construction"."""
    head, _, rest = text.partition(" ")
    words = rest if rest and not (head.isascii() and any(ch.isalnum() for ch in head)) else text
    if words in SHORT:
        return SHORT[words]
    if words.endswith(")") and "(" in words and len(words) - words.rindex("(") <= 10:
        words = words[:words.rindex("(")].rstrip()
    return words


# tools named without their symbol (the quick buttons' "Sketch", "Push/Pull"…) → icons, beyond BY_TEXT's
MORE_LABELS = {"sketch": "sketch_face", "delete": "delete", "push/pull": "pushpull", "offset": "offset_face",
               "mirror": "mirror_body", "split": "split", "material…": "rendered", "colour…": "smooth",
               "isolate": "fit", "see-through": "shaded", "mass…": "mass", "joint": "joint", "union": "union",
               "subtract": "subtract", "intersect": "intersect", "move": "move", "pattern": "pattern",
               "extrude": "extrude", "revolve": "revolve", "loop": "select", "tangent chain": "select",
               "curve": "curve", "edit image": "ref_image", "edit text": "text", "flush": "flush",
               "normal geometry": "normal", "scale": "scale", "slide": "slide", "tilt": "tilt", "play": "play"}
# the settings bar's choice words → icons (their value first: "add", "cut"…; else their word)
CHOICES = {"add": "add", "cut": "cut", "new": "new_body", "union": "union", "subtract": "subtract",
           "intersect": "intersect", "move": "move", "copy": "copy", "keep": "copy"}
_BY_LABEL: dict[str, str] = {}


def for_action(text: str) -> str | None:
    """The icon for a tool's name as an action shows it, or else as its name alone reads ("✏️ Sketch"
    and "Sketch" alike)."""
    if text in BY_TEXT:
        return BY_TEXT[text]
    if not _BY_LABEL:
        for t, k in BY_TEXT.items():
            _BY_LABEL.setdefault(label(t).lower(), k)
        _BY_LABEL.update(MORE_LABELS)
    return _BY_LABEL.get(label(text).lower())


def set_colours(fg: str, acc: str):
    """The colours icons are drawn in from now on (the theme's text colour and its accent)."""
    _colours.update(fg=fg, acc=acc)
    _render.cache_clear()


@lru_cache(maxsize=None)
def _render(name: str, size: int, fg: str, acc: str, disabled: bool) -> QPixmap:
    body = ICONS.get(name, ICONS["step_other"])
    if disabled:
        fg = acc = "#9a9ea6"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24">'
           + body.replace('"F"', f'"{fg}"').replace('"A"', f'"{acc}"') + "</svg>")
    r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF(0, 0, size, size))
    p.end()
    return QPixmap.fromImage(img)


def icon(name: str, fg: str | None = None, acc: str | None = None) -> QIcon:
    """The icon, sharp at the sizes toolbars use (and greyed when disabled); in the theme's colours
    unless others are given (white, say, over the view)."""
    fg, acc = fg or _colours["fg"], acc or _colours["acc"]
    ic = QIcon()
    for size in (16, 20, 24, 32, 48, 64):
        ic.addPixmap(_render(name, size, fg, acc, False), QIcon.Normal)
        ic.addPixmap(_render(name, size, fg, acc, True), QIcon.Disabled)
    return ic


def colours_for(dark: bool) -> tuple[str, str]:
    return ("#e6e8ec", "#5b9bff") if dark else (FG, ACC)


__all__ = ["ICONS", "BY_TEXT", "BY_KIND", "CHOICES", "icon", "label", "for_action", "set_colours", "colours_for"]
