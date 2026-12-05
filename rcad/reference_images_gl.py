"""Drawing sketches' reference images: each picture is a texture on a quad on the sketch plane,
see-through by its opacity, under the sketch's curves. Textures are made once per picture."""
from __future__ import annotations

import numpy as np
from OpenGL import GL

from .reference_images import rgba

_MAX_KEPT = 16


def _texture(view, im: dict) -> int | None:
    cache = view.__dict__.setdefault("_image_textures", {})
    key = hash(im["data"])  # (a str keeps its hash, so this is cheap after the first time)
    if key in cache:
        return cache[key]
    try:
        pixels, w, h = rgba(im)
    except Exception:
        cache[key] = None
        return None
    if len(cache) >= _MAX_KEPT:
        for tex in cache.values():
            if tex:
                GL.glDeleteTextures([tex])
        cache.clear()
    tex = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    cache[key] = tex
    return tex


def draw(view, sk, selected: set, faded: bool = False):
    pl = sk.plane
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
    for k, im in enumerate(sk.images):
        corners = [pl.to3d(*q) for q in sk.image_corners(k)]
        tex = _texture(view, im)
        if tex:
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_MODULATE)
            GL.glColor4f(1, 1, 1, float(im["opacity"]) * (0.5 if faded else 1.0))
            GL.glBegin(GL.GL_QUADS)
            for p, (s, t) in zip(corners, ((0, 1), (1, 1), (1, 0), (0, 0))):  # rows run from the top
                GL.glTexCoord2f(s, t)
                GL.glVertex3f(*p)
            GL.glEnd()
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glDisable(GL.GL_TEXTURE_2D)
        if faded:
            continue
        on = ("i", k) in selected  # its frame: what is picked to move or change it
        GL.glColor4f(*(view.theme.sketch_select if on else (0.55, 0.6, 0.7)), 1.0 if on else 0.7)
        GL.glLineWidth(2.5 if on else 1.0)
        GL.glEnable(GL.GL_LINE_STIPPLE)
        GL.glLineStipple(2, 0x0F0F)
        GL.glBegin(GL.GL_LINE_LOOP)
        for p in corners:
            GL.glVertex3f(*p)
        GL.glEnd()
        GL.glDisable(GL.GL_LINE_STIPPLE)
        GL.glLineWidth(1)
    GL.glDisable(GL.GL_BLEND)
