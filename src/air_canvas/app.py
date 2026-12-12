"""Main AirCanvas application loop coordinating camera, tracking, canvas, and UI."""

import time
from typing import Optional, Tuple

import cv2

from .canvas import DrawingCanvas
from .config import (
    AppConfig,
    BRUSH_SIZES,
    BackgroundMode,
    DEFAULT_PALETTE,
    GestureState,
    ToolType,
)
from .gestures import HandTracker
from .smoothing import OneEuroFilter2D
from .ui import ToolbarButton, ToolbarUI, UIState

Point2D = Tuple[int, int]
SHAPE_TOOLS = {ToolType.LINE, ToolType.RECTANGLE, ToolType.CIRCLE}
BACKGROUND_ORDER = (
    BackgroundMode.CAMERA,
    BackgroundMode.DARK,
    BackgroundMode.WHITEBOARD,
    BackgroundMode.GRID,
)


class AirCanvasApp:
    """Interactive computer-vision drawing studio."""

    def __init__(self, config: Optional[AppConfig] = None, split_view: bool = False) -> None:
        self.config = config or AppConfig()
        self.split_view = split_view
        self.ui_state = UIState(
            brush_size=self.config.canvas.default_brush_size,
            background_mode=self.config.initial_background,
            show_hud=self.config.show_hud,
            show_help=self.config.show_help,
        )
        self._smoother = OneEuroFilter2D(
            min_cutoff=self.config.tracking.min_cutoff,
            beta=self.config.tracking.beta,
            d_cutoff=self.config.tracking.d_cutoff,
        )
        self._prev_draw_point: Optional[Point2D] = None
        self._prev_erase_point: Optional[Point2D] = None
        self._stroke_snapshot_taken: bool = False
        self._erase_snapshot_taken: bool = False
        self._shape_start: Optional[Point2D] = None
        self._shape_end: Optional[Point2D] = None
        self._hover_target_id: Optional[str] = None
        self._hover_start_time: float = 0.0
        self._hover_triggered: bool = False
        self._last_camera_frame = None

    def _notify(self, message: str, duration: float = 2.0) -> None:
        self.ui_state.toast_message = message
        self.ui_state.toast_until = time.monotonic() + duration

    def _reset_active_stroke(self, canvas: DrawingCanvas) -> None:
        """Finalize any in-progress stroke or shape preview cleanly."""
        if self._shape_start is not None and self._shape_end is not None:
            if self.ui_state.active_tool in SHAPE_TOOLS:
                canvas.commit_shape(
                    self.ui_state.active_tool,
                    self._shape_start,
                    self._shape_end,
                    self.ui_state.active_color.bgr,
                    self.ui_state.brush_size,
                )
        self._prev_draw_point = None
        self._prev_erase_point = None
        self._stroke_snapshot_taken = False
        self._erase_snapshot_taken = False
        self._shape_start = None
        self._shape_end = None

    def _apply_button_action(self, btn: ToolbarButton, canvas: DrawingCanvas) -> None:
        """Execute a toolbar button selection or action."""
        if btn.category == "color" and btn.color is not None:
            idx = int(btn.action_id.split(":")[1])
            self.ui_state.active_color = DEFAULT_PALETTE[idx]
            if self.ui_state.active_tool == ToolType.ERASER:
                self.ui_state.active_tool = ToolType.BRUSH
            self._notify(f"Color: {self.ui_state.active_color.name}")
        elif btn.category == "tool" and btn.tool is not None:
            self.ui_state.active_tool = btn.tool
            self._notify(f"Tool: {btn.tool.value}")
        elif btn.category == "size" and btn.brush_size is not None:
            self.ui_state.brush_size = btn.brush_size
            self._notify(f"Brush Size: {btn.brush_size}px")
        elif btn.action_id == "action:undo":
            if canvas.undo():
                self._notify("Undo")
        elif btn.action_id == "action:redo":
            if canvas.redo():
                self._notify("Redo")
        elif btn.action_id == "action:clear":
            canvas.clear()
            self._notify("Canvas Cleared")
        elif btn.action_id == "action:mode":
            self._cycle_background()
        elif btn.action_id == "action:save":
            saved = canvas.export_png(
                mode=self.ui_state.background_mode,
                camera_frame=self._last_camera_frame,
            )
            self._notify(f"Saved: {saved.name}", duration=2.6)

    def _cycle_background(self) -> None:
        idx = BACKGROUND_ORDER.index(self.ui_state.background_mode)
        self.ui_state.background_mode = BACKGROUND_ORDER[(idx + 1) % len(BACKGROUND_ORDER)]
        self._notify(f"View: {self.ui_state.background_mode.value}")

    def _handle_key(self, key: int, canvas: DrawingCanvas) -> bool:
        """Process keyboard shortcuts. Returns False when user requests exit."""
        if key in (ord("q"), ord("Q"), 27):  # q or Esc
            return False
        if key in (ord("h"), ord("H")):
            self.ui_state.show_help = not self.ui_state.show_help
        elif key in (ord("c"), ord("C")):
            canvas.clear()
            self._notify("Canvas Cleared")
        elif key in (ord("z"), ord("Z"), 26):  # z or Ctrl+Z
            if canvas.undo():
                self._notify("Undo")
        elif key in (ord("y"), ord("Y")):
            if canvas.redo():
                self._notify("Redo")
        elif key in (ord("s"), ord("S")):
            saved = canvas.export_png(
                mode=self.ui_state.background_mode,
                camera_frame=self._last_camera_frame,
            )
            self._notify(f"Saved: {saved.name}", duration=2.6)
        elif key in (ord("b"), ord("B")):
            self._cycle_background()
        elif key in (ord("l"), ord("L")):
            self.config.show_landmarks = not self.config.show_landmarks
            self._notify(f"Landmarks: {'On' if self.config.show_landmarks else 'Off'}")
        elif key == ord(" "):
            self.ui_state.show_hud = not self.ui_state.show_hud
        elif key == ord("["):
            sizes = list(BRUSH_SIZES)
            idx = sizes.index(self.ui_state.brush_size) if self.ui_state.brush_size in sizes else 1
            self.ui_state.brush_size = sizes[max(0, idx - 1)]
            self._notify(f"Brush Size: {self.ui_state.brush_size}px")
        elif key == ord("]"):
            sizes = list(BRUSH_SIZES)
            idx = sizes.index(self.ui_state.brush_size) if self.ui_state.brush_size in sizes else 1
            self.ui_state.brush_size = sizes[min(len(sizes) - 1, idx + 1)]
            self._notify(f"Brush Size: {self.ui_state.brush_size}px")
        elif ord("1") <= key <= ord("6"):
            idx = key - ord("1")
            if idx < len(DEFAULT_PALETTE):
                self.ui_state.active_color = DEFAULT_PALETTE[idx]
                self._notify(f"Color: {self.ui_state.active_color.name}")
        return True

    def run(self) -> int:
        """Start webcam capture and interactive rendering loop."""
        cap = cv2.VideoCapture(self.config.camera.device_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera device {self.config.camera.device_index}. "
                "Verify a webcam is connected and not in use by another application."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            raise RuntimeError("Webcam opened, but failed to capture initial frame.")

        height, width = first_frame.shape[:2]
        canvas = DrawingCanvas(width, height, self.config.canvas)
        ui = ToolbarUI(width, height)

        cv2.namedWindow(self.config.window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.config.window_title, width, height)
        if self.split_view:
            cv2.namedWindow("AirCanvas - Whiteboard", cv2.WINDOW_NORMAL)

        prev_time = time.monotonic()
        fps = 0.0

        try:
            with HandTracker(self.config.tracking) as tracker:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break

                    if self.config.camera.mirror:
                        frame = cv2.flip(frame, 1)

                    self._last_camera_frame = frame
                    now = time.monotonic()
                    dt = now - prev_time
                    if dt > 0:
                        fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                    prev_time = now

                    gesture_state, obs = tracker.process(
                        frame, draw_landmarks=self.config.show_landmarks
                    )

                    cursor: Optional[Point2D] = None
                    if obs is not None:
                        raw_pt = (
                            obs.palm_center
                            if gesture_state == GestureState.ERASE
                            else obs.index_tip
                        )
                        cursor = self._smoother.filter(raw_pt, now)
                    else:
                        self._smoother.reset()

                    self._process_interaction(gesture_state, cursor, now, canvas, ui)

                    preview_shape = None
                    if (
                        self._shape_start is not None
                        and self._shape_end is not None
                        and self.ui_state.active_tool in SHAPE_TOOLS
                    ):
                        preview_shape = (
                            self.ui_state.active_tool,
                            self._shape_start,
                            self._shape_end,
                            self.ui_state.active_color.bgr,
                            self.ui_state.brush_size,
                        )

                    composited = canvas.composite(
                        mode=self.ui_state.background_mode,
                        camera_frame=frame,
                        preview_shape=preview_shape,
                    )

                    rendered = ui.render(
                        composited,
                        ui_state=self.ui_state,
                        gesture_state=gesture_state,
                        fps=fps,
                        cursor=cursor,
                        now=now,
                        can_undo=canvas.can_undo,
                        can_redo=canvas.can_redo,
                    )
                    cv2.imshow(self.config.window_title, rendered)

                    if self.split_view:
                        board = canvas.composite(
                            mode=BackgroundMode.WHITEBOARD,
                            preview_shape=preview_shape,
                        )
                        cv2.imshow("AirCanvas - Whiteboard", board)

                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self._handle_key(key, canvas):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()

        return 0

    def _process_interaction(
        self,
        gesture_state: GestureState,
        cursor: Optional[Point2D],
        now: float,
        canvas: DrawingCanvas,
        ui: ToolbarUI,
    ) -> None:
        """Update toolbar dwell selection, freehand strokes, shapes, or erasing."""
        if cursor is None:
            self._reset_active_stroke(canvas)
            self._clear_hover()
            return

        # Toolbar selection via hover gesture (two fingers up)
        if gesture_state == GestureState.HOVER and self.ui_state.show_hud:
            self._reset_active_stroke(canvas)
            btn = ui.hit_test(cursor)
            if btn is not None:
                if btn.action_id != self._hover_target_id:
                    self._hover_target_id = btn.action_id
                    self._hover_start_time = now
                    self._hover_triggered = False

                elapsed = now - self._hover_start_time
                dwell = self.config.tracking.hover_dwell_seconds
                self.ui_state.hovered_button_id = btn.action_id
                self.ui_state.hover_progress = min(1.0, elapsed / dwell)

                if elapsed >= dwell and not self._hover_triggered:
                    self._apply_button_action(btn, canvas)
                    self._hover_triggered = True
            else:
                self._clear_hover()
            return

        self._clear_hover()

        if gesture_state == GestureState.ERASE:
            self._prev_draw_point = None
            self._stroke_snapshot_taken = False
            self._shape_start = None
            self._shape_end = None
            if not self._erase_snapshot_taken:
                canvas.push_undo_snapshot()
                self._erase_snapshot_taken = True
            prev = self._prev_erase_point or cursor
            canvas.erase_segment(prev, cursor, self.ui_state.brush_size)
            self._prev_erase_point = cursor
            return

        if gesture_state == GestureState.DRAW:
            self._prev_erase_point = None

            # Prevent accidental strokes over the toolbar area
            if self.ui_state.show_hud and ui.is_in_toolbar(cursor) and self._shape_start is None:
                return

            tool = self.ui_state.active_tool
            if tool == ToolType.ERASER:
                self._stroke_snapshot_taken = False
                if not self._erase_snapshot_taken:
                    canvas.push_undo_snapshot()
                    self._erase_snapshot_taken = True
                prev = self._prev_draw_point or cursor
                canvas.erase_segment(prev, cursor, self.ui_state.brush_size)
                self._prev_draw_point = cursor
            elif tool in SHAPE_TOOLS:
                self._erase_snapshot_taken = False
                if self._shape_start is None:
                    self._shape_start = cursor
                self._shape_end = cursor
            else:
                self._erase_snapshot_taken = False
                if not self._stroke_snapshot_taken:
                    canvas.push_undo_snapshot()
                    self._stroke_snapshot_taken = True
                prev = self._prev_draw_point or cursor
                canvas.draw_segment(
                    prev,
                    cursor,
                    self.ui_state.active_color.bgr,
                    self.ui_state.brush_size,
                    highlighter=(tool == ToolType.HIGHLIGHTER),
                )
                self._prev_draw_point = cursor
            return

        # IDLE / NONE
        self._reset_active_stroke(canvas)

    def _clear_hover(self) -> None:
        self._hover_target_id = None
        self._hover_triggered = False
        self.ui_state.hovered_button_id = None
        self.ui_state.hover_progress = 0.0
