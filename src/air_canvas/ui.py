"""Modern translucent HUD, toolbar hit-testing, dwell progress, and help overlay."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    BGRColor,
    BRUSH_SIZES,
    BackgroundMode,
    ColorSwatch,
    DEFAULT_PALETTE,
    GestureState,
    ToolType,
)

Point2D = Tuple[int, int]
Rect = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class ToolbarButton:
    """Clickable/hoverable UI element in the top toolbar."""

    action_id: str
    label: str
    category: str  # "color", "tool", "size", "action"
    rect: Rect
    color: Optional[BGRColor] = None
    tool: Optional[ToolType] = None
    brush_size: Optional[int] = None

    def contains(self, point: Point2D) -> bool:
        x, y = point
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass
class UIState:
    """Current UI selection and transient status state."""

    active_color: ColorSwatch = DEFAULT_PALETTE[0]
    active_tool: ToolType = ToolType.BRUSH
    brush_size: int = 8
    background_mode: BackgroundMode = BackgroundMode.CAMERA
    show_hud: bool = True
    show_help: bool = False
    hovered_button_id: Optional[str] = None
    hover_progress: float = 0.0
    toast_message: str = ""
    toast_until: float = 0.0


class ToolbarUI:
    """Renders the AirCanvas HUD and resolves toolbar button hit-testing."""

    TOOLBAR_HEIGHT = 76
    STATUS_HEIGHT = 36

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.buttons: List[ToolbarButton] = self._build_layout(width)

    def resize(self, width: int, height: int) -> None:
        """Rebuild layout if frame dimensions change."""
        if width != self.width or height != self.height:
            self.width = width
            self.height = height
            self.buttons = self._build_layout(width)

    @staticmethod
    def _build_layout(width: int) -> List[ToolbarButton]:
        """Compute responsive button rectangles across the top toolbar."""
        buttons: List[ToolbarButton] = []
        y1, y2 = 12, 64

        margin = 14
        usable = max(560, width - 2 * margin)
        gap = 5
        section_gap = 12
        fixed_gaps = 17 * gap + 3 * section_gap
        available_for_buttons = max(400, usable - fixed_gaps)

        # Proportional unit width across all 21 toolbar buttons:
        # 6 swatches (1.0), 6 tools (1.65), 4 sizes (0.9), 5 actions (1.55) -> 27.25 units
        unit = available_for_buttons / 27.25
        swatch_w = max(12, int(unit * 1.0))
        tool_w = max(20, int(unit * 1.65))
        size_w = max(12, int(unit * 0.9))
        act_w = max(20, int(unit * 1.55))

        x = margin

        # 1. Color swatches (6)
        for idx, swatch in enumerate(DEFAULT_PALETTE):
            buttons.append(
                ToolbarButton(
                    action_id=f"color:{idx}",
                    label=swatch.shortcut,
                    category="color",
                    rect=(x, y1 + 4, x + swatch_w, y2 - 4),
                    color=swatch.bgr,
                )
            )
            x += swatch_w + gap

        x += section_gap - gap

        # 2. Tool buttons (6)
        tool_specs = [
            (ToolType.BRUSH, "Brush"),
            (ToolType.HIGHLIGHTER, "Glow"),
            (ToolType.LINE, "Line"),
            (ToolType.RECTANGLE, "Rect"),
            (ToolType.CIRCLE, "Circle"),
            (ToolType.ERASER, "Erase"),
        ]
        for tool, label in tool_specs:
            buttons.append(
                ToolbarButton(
                    action_id=f"tool:{tool.name}",
                    label=label,
                    category="tool",
                    rect=(x, y1, x + tool_w, y2),
                    tool=tool,
                )
            )
            x += tool_w + gap

        x += section_gap - gap

        # 3. Brush size presets (4)
        for size in BRUSH_SIZES:
            buttons.append(
                ToolbarButton(
                    action_id=f"size:{size}",
                    label=str(size),
                    category="size",
                    rect=(x, y1 + 6, x + size_w, y2 - 6),
                    brush_size=size,
                )
            )
            x += size_w + gap

        # 4. Right-aligned action buttons (5)
        action_specs = [
            ("action:undo", "Undo"),
            ("action:redo", "Redo"),
            ("action:clear", "Clear"),
            ("action:mode", "Mode"),
            ("action:save", "Save"),
        ]
        total_act_w = len(action_specs) * act_w + (len(action_specs) - 1) * gap
        act_x = width - margin - total_act_w
        for action_id, label in action_specs:
            buttons.append(
                ToolbarButton(
                    action_id=action_id,
                    label=label,
                    category="action",
                    rect=(act_x, y1, act_x + act_w, y2),
                )
            )
            act_x += act_w + gap

        return buttons

    def hit_test(self, point: Point2D) -> Optional[ToolbarButton]:
        """Return the button containing the given point, if any."""
        for btn in self.buttons:
            if btn.contains(point):
                return btn
        return None

    def is_in_toolbar(self, point: Point2D) -> bool:
        """Return True when the cursor is inside the top toolbar zone."""
        return point[1] <= self.TOOLBAR_HEIGHT

    @staticmethod
    def _blend_rect(
        frame: np.ndarray, rect: Rect, color: BGRColor, alpha: float
    ) -> None:
        x1, y1, x2, y2 = rect
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        overlay = np.empty_like(roi)
        overlay[:] = color
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)

    def render(
        self,
        frame: np.ndarray,
        ui_state: UIState,
        gesture_state: GestureState,
        fps: float,
        cursor: Optional[Point2D],
        now: float,
        can_undo: bool,
        can_redo: bool,
    ) -> np.ndarray:
        """Draw toolbar, status bar, cursor reticle, toast, and optional help card."""
        if ui_state.show_hud:
            self._render_toolbar(frame, ui_state, can_undo, can_redo)
            self._render_status_bar(frame, ui_state, gesture_state, fps)

        if cursor is not None:
            self._render_cursor(frame, cursor, ui_state, gesture_state)

        if ui_state.toast_message and now < ui_state.toast_until:
            self._render_toast(frame, ui_state.toast_message)

        if ui_state.show_help:
            self._render_help_overlay(frame)

        return frame

    def _render_toolbar(
        self,
        frame: np.ndarray,
        ui_state: UIState,
        can_undo: bool,
        can_redo: bool,
    ) -> None:
        self._blend_rect(frame, (0, 0, self.width, self.TOOLBAR_HEIGHT), (20, 22, 28), 0.80)
        cv2.line(
            frame,
            (0, self.TOOLBAR_HEIGHT),
            (self.width, self.TOOLBAR_HEIGHT),
            (65, 72, 88),
            1,
        )

        for btn in self.buttons:
            x1, y1, x2, y2 = btn.rect
            is_hovered = btn.action_id == ui_state.hovered_button_id
            is_active = False

            if btn.category == "color":
                is_active = btn.color == ui_state.active_color.bgr
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                radius = max(12, min(x2 - x1, y2 - y1) // 2 - 2)
                if is_active:
                    cv2.circle(frame, (cx, cy), radius + 4, (255, 255, 255), 2, cv2.LINE_AA)
                elif is_hovered:
                    cv2.circle(frame, (cx, cy), radius + 3, (170, 210, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), radius, btn.color or (255, 255, 255), -1, cv2.LINE_AA)
                if is_hovered and ui_state.hover_progress > 0:
                    end_angle = int(360 * min(1.0, ui_state.hover_progress))
                    cv2.ellipse(
                        frame,
                        (cx, cy),
                        (radius + 5, radius + 5),
                        -90,
                        0,
                        end_angle,
                        (0, 220, 255),
                        2,
                        cv2.LINE_AA,
                    )
                continue

            if btn.category == "tool":
                is_active = btn.tool == ui_state.active_tool
            elif btn.category == "size":
                is_active = btn.brush_size == ui_state.brush_size

            disabled = (btn.action_id == "action:undo" and not can_undo) or (
                btn.action_id == "action:redo" and not can_redo
            )

            bg_color: BGRColor
            if is_active:
                bg_color = (74, 128, 220)
            elif is_hovered:
                bg_color = (62, 70, 88)
            else:
                bg_color = (38, 42, 52)

            cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1, cv2.LINE_AA)
            border_color = (230, 235, 245) if is_active else (85, 92, 110)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)

            if is_hovered and ui_state.hover_progress > 0:
                fill_w = int((x2 - x1) * min(1.0, ui_state.hover_progress))
                cv2.rectangle(
                    frame, (x1, y2 - 4), (x1 + fill_w, y2), (0, 220, 255), -1
                )

            if btn.category == "size":
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                dot_r = max(2, (btn.brush_size or 6) // 2)
                dot_color = (255, 255, 255) if is_active else (195, 200, 212)
                cv2.circle(frame, (cx, cy), dot_r, dot_color, -1, cv2.LINE_AA)
            else:
                text_color = (120, 125, 138) if disabled else (242, 245, 250)
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.45
                (tw, th), _ = cv2.getTextSize(btn.label, font, scale, 1)
                tx = x1 + ((x2 - x1) - tw) // 2
                ty = y1 + ((y2 - y1) + th) // 2
                cv2.putText(frame, btn.label, (tx, ty), font, scale, text_color, 1, cv2.LINE_AA)

    def _render_status_bar(
        self,
        frame: np.ndarray,
        ui_state: UIState,
        gesture_state: GestureState,
        fps: float,
    ) -> None:
        y1 = self.height - self.STATUS_HEIGHT
        self._blend_rect(frame, (0, y1, self.width, self.height), (18, 20, 25), 0.82)
        cv2.line(frame, (0, y1), (self.width, y1), (65, 72, 88), 1)

        badge_colors: Dict[GestureState, BGRColor] = {
            GestureState.DRAW: (70, 190, 95),
            GestureState.HOVER: (220, 155, 50),
            GestureState.ERASE: (75, 80, 235),
            GestureState.IDLE: (100, 108, 122),
            GestureState.NONE: (65, 70, 82),
        }
        badge_color = badge_colors.get(gesture_state, (90, 90, 90))
        cv2.rectangle(frame, (12, y1 + 6), (118, self.height - 6), badge_color, -1)
        cv2.putText(
            frame,
            gesture_state.value.upper(),
            (22, self.height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        info_text = (
            f"Tool: {ui_state.active_tool.value}  |  "
            f"Color: {ui_state.active_color.name}  |  "
            f"Size: {ui_state.brush_size}px  |  "
            f"View: {ui_state.background_mode.value}"
        )
        cv2.putText(
            frame,
            info_text,
            (134, self.height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 226, 236),
            1,
            cv2.LINE_AA,
        )

        right_text = f"FPS: {fps:4.1f}  |  [H] Help  [Q] Quit"
        (tw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(
            frame,
            right_text,
            (max(14, self.width - tw - 14), self.height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 190, 208),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _render_cursor(
        frame: np.ndarray,
        cursor: Point2D,
        ui_state: UIState,
        gesture_state: GestureState,
    ) -> None:
        if gesture_state == GestureState.ERASE:
            r = max(12, int(round(ui_state.brush_size * 1.6)))
            cv2.circle(frame, cursor, r, (75, 80, 235), 2, cv2.LINE_AA)
            cv2.circle(frame, cursor, 3, (255, 255, 255), -1, cv2.LINE_AA)
        elif gesture_state == GestureState.HOVER:
            cv2.circle(frame, cursor, 12, (255, 215, 70), 2, cv2.LINE_AA)
            cv2.circle(frame, cursor, 3, (255, 255, 255), -1, cv2.LINE_AA)
        elif gesture_state == GestureState.DRAW:
            r = max(4, ui_state.brush_size // 2)
            color = ui_state.active_color.bgr
            cv2.circle(frame, cursor, r + 2, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, cursor, r, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, cursor, 7, (170, 175, 190), 1, cv2.LINE_AA)

    def _render_toast(self, frame: np.ndarray, message: str) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(message, font, 0.52, 1)
        pad_x, pad_y = 18, 10
        x1 = (self.width - tw) // 2 - pad_x
        y1 = self.TOOLBAR_HEIGHT + 16
        x2 = x1 + tw + 2 * pad_x
        y2 = y1 + th + 2 * pad_y
        self._blend_rect(frame, (x1, y1, x2, y2), (24, 28, 36), 0.88)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 150, 240), 1, cv2.LINE_AA)
        cv2.putText(
            frame, message, (x1 + pad_x, y2 - pad_y), font, 0.52, (245, 248, 252), 1, cv2.LINE_AA
        )

    def _render_help_overlay(self, frame: np.ndarray) -> None:
        card_w = min(680, self.width - 80)
        card_h = min(400, self.height - 140)
        x1 = (self.width - card_w) // 2
        y1 = (self.height - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h

        self._blend_rect(frame, (x1, y1, x2, y2), (18, 20, 26), 0.92)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 145, 235), 2, cv2.LINE_AA)

        lines = [
            ("AirCanvas Studio - Controls & Shortcuts", (90, 185, 255), 0.65),
            ("", (0, 0, 0), 0.3),
            ("HAND GESTURES", (245, 210, 90), 0.52),
            ("  Index Finger Up           : Draw active tool / shape", (230, 235, 245), 0.48),
            ("  Index + Middle Fingers Up : Hover & hold on toolbar to select", (230, 235, 245), 0.48),
            ("  Open Palm (4-5 Fingers)   : Eraser brush", (230, 235, 245), 0.48),
            ("  Closed Fist               : Pause drawing (lift pen)", (230, 235, 245), 0.48),
            ("", (0, 0, 0), 0.3),
            ("KEYBOARD SHORTCUTS", (245, 210, 90), 0.52),
            ("  1-6 : Switch Color        [ / ] : Brush Size -/+", (230, 235, 245), 0.48),
            ("  Z / Y : Undo / Redo       C : Clear Canvas", (230, 235, 245), 0.48),
            ("  B : Cycle Backdrop Mode   S : Save PNG to exports/", (230, 235, 245), 0.48),
            ("  L : Toggle Landmarks      H : Toggle Help   Q/Esc : Quit", (230, 235, 245), 0.48),
        ]

        cy = y1 + 36
        for text, color, scale in lines:
            if text:
                cv2.putText(
                    frame,
                    text,
                    (x1 + 26, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            cy += 26
