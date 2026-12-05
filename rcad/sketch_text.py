"""Sketch text (X): click where the baseline starts, then type the words, size, angle, font and style
in the settings bar with the letters previewed as you go. The letters are outlines like any other
curves: they make regions to extrude (letters with holes keep them), cut or emboss.

Double-clicking a text edits it again; dragging it moves it by its anchor point, which can also be
dimensioned or held like any other point."""
from __future__ import annotations

from .sketch import FONTS, STYLES
from .tool_bar import Choice, Number, Words

FONT_WORDS = [("sans", "Sans"), ("serif", "Serif"), ("mono", "Mono")]
STYLE_WORDS = [("regular", "Regular"), ("bold", "Bold"), ("italic", "Italic")]
assert {k for k, _ in FONT_WORDS} == set(FONTS) and {k for k, _ in STYLE_WORDS} == set(STYLES)


class SketchTextMixin:
    """Mixed into MainWindow."""

    last_text = {"text": "Text", "size": 10.0, "angle": 0.0, "font": "sans", "style": "regular"}

    def _text_click(self, x, y, mods):
        snap = self.sketcher.snap_at(x, y, mods)
        if snap is None:
            return
        self.place_sketch_text(snap.uv, snap.point)

    def place_sketch_text(self, uv, point: int | None = None):
        """New text with its baseline starting at uv (on an existing point when given)."""
        self._push_sketch_undo()
        sk = self.sketch
        at = point if point is not None else sk.add_point(*uv)
        last = self.last_text
        i = sk.add_text(at, last["text"], last["size"], last["angle"], last["font"], last["style"])
        self._text_session(i, new=True)

    def edit_sketch_text(self, i: int):
        """Change text i's words, size, angle, font or style (one undo step)."""
        if self.mode != "sketch" or not 0 <= i < len(self.sketch.texts):
            return
        self._push_sketch_undo()
        self._text_session(i, new=False)

    def _text_session(self, i: int, new: bool):
        sk, index = self.sketch, self.sketch_index
        stack = self._sketch_undo.get(index) or [None]
        before = stack[-1]  # the sketch as it was (taken just now)
        t = sk.texts[i]
        items = [Words("text", "Text", t["text"]),
                 Number("size", "Size", t["size"], lo=0.01, hi=1e5),
                 Number("angle", "Angle", t["angle"], quantity="angle", lo=-360, hi=360),
                 Choice("font", "Font", FONT_WORDS, t["font"]),
                 Choice("style", "Style", STYLE_WORDS, t["style"])]

        def preview(v):
            if not v["text"].strip():
                return "Type some text"
            t.update(text=v["text"], size=v["size"], angle=v["angle"], font=v["font"], style=v["style"])
            sk.version += 1
            try:
                faces = sk.text_faces(i)
            except Exception as e:  # (a font that can't be read)
                return f"Can't draw that text: {e}"
            self.view.sketch_sel = {("t", i)}
            self._update_regions()
            self.view.update()
            return None if faces else "Type some text"

        def restore():
            if before is not None:
                self._sketch_restoring = True
                try:
                    self._restore_sketch(before, index)
                finally:
                    self._sketch_restoring = False
                st = self._sketch_undo.get(index)
                if st:
                    st.pop()

        def done():
            SketchTextMixin.last_text = {k: t[k] for k in ("text", "size", "angle", "font", "style")}
            self.view.sketch_sel.clear()
            self.mark_dirty()
            self._update_regions()
            self.statusBar().showMessage("Text placed: select its letters' regions to extrude them; "
                                         "double-click it to change it." if new else "Text changed.", 5000)

        self._open_session("Text" if new else "Edit text", items, preview, lambda: None, restore, done)
