"""Touch screens, touchpads and pens.

- Pinch (two fingers on a touch screen, or a touchpad's pinch) zooms at the fingers; moving the two
  fingers together pans; turning them rolls the view.
- One finger, or a pen, works as the left mouse button (Qt turns them into mouse presses): tap to
  pick, drag to orbit, draw or drag geometry. A pen's side button is the right button.
- Holding a finger or the pen still for a moment (LONG_PRESS_MS) is a right-click: it steps back or
  opens the selection's tools, as right-clicking does.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QInputDevice

LONG_PRESS_MS = 550
LONG_PRESS_SLOP = 10.0  # px the finger may wander and still be holding still
ZOOM_STEP = 0.9  # Camera.zoom: each step scales the distance by this


def from_touch_or_pen(event) -> bool:
    """Whether a mouse event came from a finger or a pen (rather than a mouse)."""
    try:
        kind = event.device().type()
    except AttributeError:
        return False
    return kind in (QInputDevice.DeviceType.TouchScreen, QInputDevice.DeviceType.TouchPad,
                    QInputDevice.DeviceType.Stylus, QInputDevice.DeviceType.Airbrush)


class TouchMixin:
    """Mixed into the Viewport: gestures and the long press."""

    def _init_touch(self):
        self.setAttribute(Qt.WA_AcceptTouchEvents, True)
        self.grabGesture(Qt.PinchGesture)
        self._long_timer = QTimer(self)
        self._long_timer.setSingleShot(True)
        self._long_timer.timeout.connect(self._long_press_fired)
        self._long_at = None

    # -- pinch, pan and roll with two fingers
    def pinch(self, scale: float, centre: tuple[float, float], moved: tuple[float, float] = (0.0, 0.0),
              turned: float = 0.0):
        """Fingers moved apart by `scale` (since the last step) about `centre` (view px), their middle
        moved by `moved` px and turned `turned` degrees (counter-clockwise on screen)."""
        if scale > 0 and abs(scale - 1.0) > 1e-6:
            steps = math.log(scale) / -math.log(ZOOM_STEP)  # apart: closer in
            self.camera.zoom_at(steps, self._wheel_point(*centre))
        if moved != (0.0, 0.0):
            self.camera.pan(moved[0], moved[1], self.height())
        if abs(turned) > 1e-6:
            self.camera.turn("roll", turned)
        self.update()

    def _gesture(self, event) -> bool:
        g = event.gesture(Qt.PinchGesture)
        if g is None:
            return False
        flags = g.changeFlags()
        c = self.mapFromGlobal(g.centerPoint().toPoint())
        moved = g.centerPoint() - g.lastCenterPoint() if flags & g.ChangeFlag.CenterPointChanged else QPointF()
        turned = g.rotationAngle() - g.lastRotationAngle() if flags & g.ChangeFlag.RotationAngleChanged else 0.0
        scale = g.scaleFactor() if flags & g.ChangeFlag.ScaleFactorChanged else 1.0
        self._cancel_long_press()
        self.pinch(scale, (c.x(), c.y()), (moved.x(), moved.y()), -turned)
        event.accept(g)
        return True

    def _native_gesture(self, event) -> bool:
        """A touchpad's own gestures (macOS, Wayland): pinch zooms, two-finger turn rolls."""
        kind = event.gestureType()
        p = event.position()
        if kind == Qt.ZoomNativeGesture:
            self.pinch(1.0 + event.value(), (p.x(), p.y()))
        elif kind == Qt.RotateNativeGesture:
            self.pinch(1.0, (p.x(), p.y()), turned=event.value())
        elif kind == Qt.SmartZoomNativeGesture:
            self.frame_all()
        else:
            return False
        return True

    def touch_event(self, event) -> bool | None:
        """Handle gesture events (True when used); None for everything else."""
        t = event.type()
        if t == QEvent.Gesture:
            return self._gesture(event)
        if t == QEvent.NativeGesture:
            return self._native_gesture(event)
        return None

    # -- long press: a right-click
    def _arm_long_press(self, event):
        if from_touch_or_pen(event) and event.button() == Qt.LeftButton:
            self._long_at = (event.position().x(), event.position().y(), event.modifiers())
            self._long_timer.start(LONG_PRESS_MS)

    def _long_press_moved(self, x: float, y: float):
        if self._long_at is not None and math.hypot(x - self._long_at[0], y - self._long_at[1]) > LONG_PRESS_SLOP:
            self._cancel_long_press()

    def _cancel_long_press(self):
        self._long_timer.stop()
        self._long_at = None

    def _long_press_fired(self):
        if self._long_at is None:
            return
        x, y, mods = self._long_at
        self._long_at = None
        self.long_press(x, y, mods)

    def long_press(self, x: float, y: float, mods=Qt.NoModifier):
        """Held still: drop the left press (nothing is dragged or picked by it) and right-click there."""
        if self._press is not None and self.sketch is not None:
            self.sketch_mouse.emit("release", x, y)  # (a sketch drag that never moved: nothing changes)
        self._press = None
        self._dragged = False
        self._extrude_state = None
        self._fillet_state = None
        self._box_origin = None
        self.rubber.hide()
        self.clicked.emit(x, y, Qt.RightButton, mods)
        self.update()
