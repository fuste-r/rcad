"""Reference images in sketches: a photo, scan or drawing laid on the sketch plane to trace over.
It is never geometry (no regions, no snapping): just a picture behind the curves, kept in the
project file.

🖼 Image (I) in a sketch picks a file and lays it across the middle of the view; the settings bar
then sets its width (the height follows the picture), turn, where its middle is and how faint it
is. "Scale" sets its size from two points: click two things on the picture whose real distance you
know, then type that distance. Drag an image by its frame to move it; double-click the frame to
change it again."""
from __future__ import annotations

import base64
import math
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .tool_bar import Number

MAX_BYTES = 20 * 1024 * 1024
MAX_TEXTURE = 2048  # pixels along the longer side once it is on the screen


def load(path: str) -> dict:
    """An image record for a sketch from a picture file (PNG, JPEG, BMP, GIF, WebP…). Raises ValueError."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) > MAX_BYTES:
        raise ValueError(f"the picture is too big ({len(data) / 1e6:.0f} MB; at most {MAX_BYTES // 1024 // 1024} MB)")
    img = QImage.fromData(data)
    if img.isNull():
        raise ValueError("that file isn't a picture rCad can read")
    return {"data": base64.b64encode(data).decode("ascii"), "name": os.path.basename(path),
            "px": [img.width(), img.height()], "u": 0.0, "v": 0.0, "width": 100.0, "angle": 0.0, "opacity": 0.6}


def rgba(im: dict) -> tuple[np.ndarray, int, int]:
    """The picture's pixels as RGBA rows from the top (h, w, 4), no bigger than MAX_TEXTURE."""
    img = QImage.fromData(base64.b64decode(im["data"]))
    if max(img.width(), img.height()) > MAX_TEXTURE:
        img = img.scaled(MAX_TEXTURE, MAX_TEXTURE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    img = img.convertToFormat(QImage.Format_RGBA8888)
    w, h = img.width(), img.height()
    rows = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
    return rows[:, :w * 4].copy().reshape(h, w, 4), w, h  # (a copy: the image's memory goes with it)


def scale_for(sk, k: int, a, b, real: float) -> float:
    """The width image k needs so that the points a and b (on the plane, on the picture as it is now)
    end up `real` mm apart."""
    now = math.dist(a, b)
    if now < 1e-9 or real <= 0:
        raise ValueError("pick two different points on the picture, and a distance above 0")
    return sk.images[k]["width"] * real / now


class ReferenceImagesMixin:
    """Mixed into MainWindow."""

    _image_scale = None  # {"k": image, "points": [...]} while sizing an image from two points
    _image_drag_from = (0.0, 0.0)

    def add_reference_image(self, path: str | None = None):
        """Pick a picture and lay it on the sketch, across the middle of the view."""
        if self.mode != "sketch":
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Reference image", "",
                                                  "Pictures (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff)")
            if not path:
                return
        try:
            im = load(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Reference image", f"Can't use {os.path.basename(path)}: {e}.")
            return
        v = self.view
        mid = v.sketch_uv(v.width() / 2, v.height() / 2) or (0.0, 0.0)
        left, right = v.sketch_uv(v.width() * 0.2, v.height() / 2), v.sketch_uv(v.width() * 0.8, v.height() / 2)
        im["u"], im["v"] = float(mid[0]), float(mid[1])
        if left is not None and right is not None:
            im["width"] = round(max(math.dist(left, right), 1.0), 1)
        self._push_sketch_undo()
        self.sketch.images.append(im)
        self._image_session(len(self.sketch.images) - 1, new=True)

    def edit_reference_image(self, k: int):
        if self.mode != "sketch" or not 0 <= k < len(self.sketch.images):
            return
        self._push_sketch_undo()
        self._image_session(k, new=False)

    def _image_session(self, k: int, new: bool):
        sk, index = self.sketch, self.sketch_index
        before = (self._sketch_undo.get(index) or [None])[-1]
        im = sk.images[k]
        items = [Number("width", "Width", im["width"], lo=1e-3, hi=1e6),
                 Number("angle", "Turn", im["angle"], quantity="angle", lo=-360, hi=360),
                 Number("u", "Middle X", im["u"], lo=-1e6, hi=1e6),
                 Number("v", "Y", im["v"], lo=-1e6, hi=1e6),
                 Number("opacity", "Opacity", im["opacity"], quantity="ratio", lo=0.05, hi=1.0)]

        def preview(values):
            for key in ("width", "angle", "u", "v", "opacity"):
                im[key] = float(values[key])
            self.view.sketch_sel = {("i", k)}
            self.view.update()
            return None

        def restore():
            if before is None:
                return
            self._sketch_restoring = True
            try:
                self._restore_sketch(before, index)
            finally:
                self._sketch_restoring = False
            st = self._sketch_undo.get(index)
            if st:
                st.pop()

        def done():
            self.view.sketch_sel.clear()
            self.mark_dirty()
            self.view.update()
            self.statusBar().showMessage(
                "Image placed: trace over it. Drag its frame to move it; double-click the frame to change it; "
                "Scale sizes it from two points you know the distance between." if new else "Image changed.", 8000)

        self._open_session("Image" if new else "Edit image", items, preview, lambda: None, restore, done)

    # -- sizing from two points
    def scale_reference_image(self, k: int):
        """Click two points on image k whose real distance you know, then type it."""
        if self.mode != "sketch" or not 0 <= k < len(self.sketch.images):
            return
        self._settle_session()
        self._image_scale = {"k": k, "points": []}
        self.view.sketch_sel = {("i", k)}
        self.statusBar().showMessage("Scale: click the first of two points on the picture whose real distance "
                                     "you know (Esc stops).", 0)

    def _image_scale_click(self, x, y) -> bool:
        """A click while scaling an image; False when not scaling."""
        s = getattr(self, "_image_scale", None)
        if s is None or self.mode != "sketch":
            return False
        uv = self.view.sketch_uv(x, y)
        if uv is None:
            return True
        s["points"].append(tuple(uv))
        self.view.preview = [np.array([self.sketch.plane.to3d(*p) for p in s["points"]] * (2 if len(s["points"]) == 1 else 1))]
        if len(s["points"]) == 1:
            self.statusBar().showMessage("Scale: now click the second point.", 0)
            return True
        self._image_scale = None
        self._image_scale_session(s["k"], *s["points"])
        return True

    def cancel_image_scale(self) -> bool:
        if getattr(self, "_image_scale", None) is None:
            return False
        self._image_scale = None
        self.view.preview = []
        self.statusBar().clearMessage()
        self.view.update()
        return True

    def _image_scale_session(self, k: int, a, b):
        self._push_sketch_undo()
        sk, index = self.sketch, self.sketch_index
        before = (self._sketch_undo.get(index) or [None])[-1]
        im = sk.images[k]
        width0, u0, v0 = im["width"], im["u"], im["v"]
        now = math.dist(a, b)
        pl = sk.plane

        def preview(values):
            try:
                w = scale_for(sk, k, a, b, values["distance"])
            except ValueError as e:
                return str(e).capitalize()
            f = w / width0  # grow about the first point, so it stays put
            im["width"] = w
            im["u"], im["v"] = a[0] + (u0 - a[0]) * f, a[1] + (v0 - a[1]) * f
            b2 = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
            self.view.preview = [np.array([pl.to3d(*a), pl.to3d(*b2)])]
            self.view.update()
            return None

        def restore():
            self.view.preview = []
            if before is None:
                return
            self._sketch_restoring = True
            try:
                self._restore_sketch(before, index)
            finally:
                self._sketch_restoring = False
            st = self._sketch_undo.get(index)
            if st:
                st.pop()

        def done():
            self.view.preview = []
            self.view.sketch_sel.clear()
            self.mark_dirty()
            self.view.update()
            self.statusBar().showMessage(f"Image scaled: it is now {im['width']:.4g} mm wide.", 5000)

        self._open_session("Scale image", [Number("distance", "Real distance", round(now, 3), lo=1e-6, hi=1e6)],
                           preview, lambda: None, restore, done)
