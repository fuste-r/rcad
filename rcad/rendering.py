"""Materials and the Rendered display style.

A body can be given a material (plastic, matte/rubber, brushed metal, polished steel, aluminium,
brass, copper, gold, wood, glass): its colour (unless the body has its own), how shiny it is and,
for glass, that it is see-through. Materials are saved with the project like colours.

The Rendered style lights the model with a key, a fill and a rim light with highlights from each
body's material, over a soft gradient backdrop with a shadow on the ground under the model, and no
grid or edges (except picked and hovered ones). 📷 Save image writes the view as a PNG without the
view cube and the axes."""
from __future__ import annotations

import numpy as np
from OpenGL import GL

# key -> (shown name, colour or None for the body's own / the theme's, specular strength, shininess 0-128, opacity)
MATERIALS = {
    "plastic": ("Plastic", None, 0.35, 40.0, 1.0),
    "matte": ("Matte / rubber", None, 0.04, 4.0, 1.0),
    "metal": ("Brushed metal", (0.62, 0.64, 0.67), 0.55, 22.0, 1.0),
    "steel": ("Polished steel", (0.72, 0.73, 0.76), 0.95, 100.0, 1.0),
    "aluminium": ("Aluminium", (0.80, 0.81, 0.83), 0.6, 45.0, 1.0),
    "brass": ("Brass", (0.78, 0.62, 0.26), 0.8, 60.0, 1.0),
    "copper": ("Copper", (0.80, 0.45, 0.30), 0.75, 55.0, 1.0),
    "gold": ("Gold", (0.90, 0.72, 0.25), 0.9, 80.0, 1.0),
    "wood": ("Wood", (0.64, 0.45, 0.28), 0.08, 8.0, 1.0),
    "glass": ("Glass", (0.70, 0.82, 0.88), 1.0, 120.0, 0.28),
}
DEFAULT = "plastic"


CUSTOM = "my:"  # the start of a custom material's key (one the project defines: Document.materials)


def custom_material(m: dict) -> tuple:
    """A project's own material {"name", "color", "density", "shine" 0..1, "clear"} as a MATERIALS entry."""
    shine = min(max(float(m.get("shine", 0.3)), 0.0), 1.0)
    colour = tuple(float(c) for c in m["color"]) if m.get("color") is not None else None
    return (str(m.get("name") or "Material"), colour, 0.04 + 0.91 * shine, 4.0 + 116.0 * shine,
            0.28 if m.get("clear") else 1.0)


def material(key, custom: dict | None = None) -> tuple:
    """(shown name, colour or None, specular strength, shininess, opacity) of a material: built in,
    or one of the project's own (custom: Document.materials); plastic for one not known."""
    if key and custom and key in custom:
        return custom_material(custom[key])
    return MATERIALS.get(key or DEFAULT, MATERIALS[DEFAULT])


def name(key, custom: dict | None = None) -> str:
    return material(key, custom)[0]


# -- the rendered style
BACKDROP = {"light": ((0.93, 0.94, 0.96), (0.70, 0.72, 0.76)), "dark": ((0.30, 0.32, 0.36), (0.09, 0.10, 0.12))}
LIGHTS = [  # (camera-space direction toward the light, diffuse, specular)
    ((-0.45, 0.65, 0.75), 0.80, 1.0),  # key: upper left, in front
    ((0.65, -0.15, 0.55), 0.30, 0.25),  # fill: right
    ((0.10, 0.55, -0.85), 0.35, 0.6),  # rim: from behind
]


def draw_backdrop(view, colours=None):
    """A soft vertical gradient over the whole view (drawn first, behind everything): `colours` (top,
    bottom), or the Rendered style's."""
    top, bottom = colours or BACKDROP["dark" if sum(view.theme.background) < 1.5 else "light"]
    GL.glDisable(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_LIGHTING)
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    GL.glBegin(GL.GL_QUADS)
    GL.glColor3f(*bottom)
    GL.glVertex2f(-1, -1)
    GL.glVertex2f(1, -1)
    GL.glColor3f(*top)
    GL.glVertex2f(1, 1)
    GL.glVertex2f(-1, 1)
    GL.glEnd()
    GL.glPopMatrix()
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPopMatrix()
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glEnable(GL.GL_LIGHTING)


def lights_on():
    """Three lights fixed to the camera (positions are given with the modelview at identity)."""
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    for k, (d, diffuse, spec) in enumerate(LIGHTS):
        light = GL.GL_LIGHT0 + k
        GL.glEnable(light)
        GL.glLightfv(light, GL.GL_POSITION, (*d, 0.0))
        GL.glLightfv(light, GL.GL_DIFFUSE, (diffuse, diffuse, diffuse, 1.0))
        GL.glLightfv(light, GL.GL_SPECULAR, (spec, spec, spec, 1.0))
        GL.glLightfv(light, GL.GL_AMBIENT, (0.0, 0.0, 0.0, 1.0))
    GL.glPopMatrix()
    GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (0.22, 0.22, 0.24, 1.0))
    GL.glLightModeli(GL.GL_LIGHT_MODEL_LOCAL_VIEWER, 1)


def lights_off():
    """Back to the usual single light."""
    for k in range(1, len(LIGHTS)):
        GL.glDisable(GL.GL_LIGHT0 + k)
    for light in (GL.GL_LIGHT0,):
        GL.glLightfv(light, GL.GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
        GL.glLightfv(light, GL.GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
    GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (0.2, 0.2, 0.2, 1.0))
    GL.glLightModeli(GL.GL_LIGHT_MODEL_LOCAL_VIEWER, 0)
    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
    GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 0.0)


def draw_bodies(view, colours, groups: dict, see_through: bool, draw=None):
    """The bodies' triangles, one draw per material with its highlights; `groups` is
    {material: (opaque ids, see-through ids)}. With `draw` (the view's buffers) the arrays are
    already bound and it draws each id list; else they are sent from memory."""
    if draw is None:
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glColorPointer(4, GL.GL_FLOAT, 0, colours)
    for key, (opaque, see) in groups.items():
        ids = see if see_through else opaque
        if not len(ids):
            continue
        _name, _c, spec, shine, _a = material(key, getattr(view, "materials", None))
        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (spec, spec, spec, 1.0))
        GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, float(shine))
        if draw is not None:
            draw(ids)
        else:
            GL.glDrawElements(GL.GL_TRIANGLES, len(ids), GL.GL_UNSIGNED_INT, ids)
    if draw is None:
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))


def shadow_matrix(ground_z: float, light=(0.25, 0.35, 1.0)) -> np.ndarray:
    """Projects points along `light` (world direction toward the light) onto the plane z = ground_z
    (column-major, for glMultMatrixf)."""
    lx, ly, lz = light
    m = np.eye(4)
    m[0, 2] = -lx / lz
    m[1, 2] = -ly / lz
    m[2, 2] = 0.0
    m[0, 3] = lx / lz * ground_z
    m[1, 3] = ly / lz * ground_z
    m[2, 3] = ground_z
    return m


def draw_shadow(view, ids, draw=None):
    """The model's shadow on the ground under it, darkening each spot once (with the stencil). With
    `draw` (the view's buffers, already bound) it draws the ids; else the vertices go from memory."""
    if not len(ids) or not len(view._verts):
        return
    ground = float(view._verts[:, 2].min()) - 1e-3 * max(view.camera.dist, 1.0)
    dark = 0.0
    GL.glDisable(GL.GL_LIGHTING)
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
    GL.glClear(GL.GL_STENCIL_BUFFER_BIT)
    GL.glEnable(GL.GL_STENCIL_TEST)
    GL.glStencilFunc(GL.GL_EQUAL, 0, 0xFF)
    GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_INCR)
    GL.glDepthMask(GL.GL_FALSE)
    GL.glColor4f(dark, dark, dark, 0.28)
    GL.glPushMatrix()
    GL.glMultMatrixf(shadow_matrix(ground).T.astype(np.float32))
    if draw is not None:
        draw(ids)
    else:
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, view._verts)
        GL.glDrawElements(GL.GL_TRIANGLES, len(ids), GL.GL_UNSIGNED_INT, ids)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
    GL.glPopMatrix()
    GL.glDepthMask(GL.GL_TRUE)
    GL.glDisable(GL.GL_STENCIL_TEST)
    GL.glDisable(GL.GL_BLEND)
    GL.glEnable(GL.GL_LIGHTING)
