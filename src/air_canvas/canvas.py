"""Layered drawing canvas engine with undo/redo, shapes, backdrops, and PNG export."""

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from .config import BGRColor, BackgroundMode, CanvasConfig, ToolType

Point2D = Tuple[int, int]


class DrawingCanvas:
    """Manages persistent stroke layers, history snapshots, and rendering."""

    def __init__(self, width: int, height: int, config: CanvasConfig) -> None:
        self.width = width
        self.height = height
        self.config = config
        self._color_layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._alpha_layer = np.zeros((height, width), dtype=np.uint8)
        self._undo_stack: Deque[Tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=config.max_undo_steps
        )
        self._redo_stack: Deque[Tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=config.max_undo_steps
        )
        self._grid_cache: Optional[np.ndarray] = None

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def push_undo_snapshot(self) -> None:
        """Save current canvas layers onto the undo stack and clear redo history."""
        self._undo_stack.append((self._color_layer.copy(), self._alpha_layer.copy()))
        self._redo_stack.clear()

    def undo(self) -> bool:
        """Restore the previous canvas snapshot if available."""
        if not self._undo_stack:
            return False
        self._redo_stack.append((self._color_layer.copy(), self._alpha_layer.copy()))
        self._color_layer, self._alpha_layer = self._undo_stack.pop()
        return True

    def redo(self) -> bool:
        """Re-apply a previously undone canvas snapshot."""
        if not self._redo_stack:
            return False
        self._undo_stack.append((self._color_layer.copy(), self._alpha_layer.copy()))
        self._color_layer, self._alpha_layer = self._redo_stack.pop()
        return True

    def clear(self) -> None:
        """Clear the drawing layer while preserving undo history."""
        if np.any(self._alpha_layer):
            self.push_undo_snapshot()
        self._color_layer.fill(0)
        self._alpha_layer.fill(0)

    def draw_segment(
        self,
        p1: Point2D,
        p2: Point2D,
        color: BGRColor,
        thickness: int,
        highlighter: bool = False,
    ) -> None:
        """Draw an anti-aliased stroke segment between two points."""
        alpha_val = int(round(255 * self.config.highlighter_alpha)) if highlighter else 255
        stroke_width = thickness * 2 if highlighter else thickness

        cv2.line(self._color_layer, p1, p2, color, stroke_width, cv2.LINE_AA)
        cv2.line(self._alpha_layer, p1, p2, alpha_val, stroke_width, cv2.LINE_AA)
        if p1 == p2:
            radius = max(1, stroke_width // 2)
            cv2.circle(self._color_layer, p1, radius, color, -1, cv2.LINE_AA)
            cv2.circle(self._alpha_layer, p1, radius, alpha_val, -1, cv2.LINE_AA)

    def erase_segment(self, p1: Point2D, p2: Point2D, thickness: int) -> None:
        """Erase strokes along the segment between two points."""
        eraser_width = max(12, int(round(thickness * self.config.eraser_multiplier)))
        cv2.line(self._alpha_layer, p1, p2, 0, eraser_width, cv2.LINE_AA)
        cv2.line(self._color_layer, p1, p2, (0, 0, 0), eraser_width, cv2.LINE_AA)
        if p1 == p2:
            cv2.circle(self._alpha_layer, p1, eraser_width // 2, 0, -1, cv2.LINE_AA)

    @staticmethod
    def draw_shape(
        target_bgr: np.ndarray,
        target_alpha: Optional[np.ndarray],
        tool: ToolType,
        start: Point2D,
        end: Point2D,
        color: BGRColor,
        thickness: int,
    ) -> None:
        """Render a geometric shape onto BGR and optional alpha buffers."""
        if tool == ToolType.LINE:
            cv2.line(target_bgr, start, end, color, thickness, cv2.LINE_AA)
            if target_alpha is not None:
                cv2.line(target_alpha, start, end, 255, thickness, cv2.LINE_AA)
        elif tool == ToolType.RECTANGLE:
            cv2.rectangle(target_bgr, start, end, color, thickness, cv2.LINE_AA)
            if target_alpha is not None:
                cv2.rectangle(target_alpha, start, end, 255, thickness, cv2.LINE_AA)
        elif tool == ToolType.CIRCLE:
            radius = max(1, int(round(np.hypot(end[0] - start[0], end[1] - start[1]))))
            cv2.circle(target_bgr, start, radius, color, thickness, cv2.LINE_AA)
            if target_alpha is not None:
                cv2.circle(target_alpha, start, radius, 255, thickness, cv2.LINE_AA)

    def commit_shape(
        self,
        tool: ToolType,
        start: Point2D,
        end: Point2D,
        color: BGRColor,
        thickness: int,
    ) -> None:
        """Commit a geometric shape to the persistent canvas with undo support."""
        self.push_undo_snapshot()
        self.draw_shape(
            self._color_layer,
            self._alpha_layer,
            tool,
            start,
            end,
            color,
            thickness,
        )

    def _get_grid_backdrop(self) -> np.ndarray:
        """Build and cache a dark studio grid background."""
        if self._grid_cache is None or self._grid_cache.shape[:2] != (self.height, self.width):
            grid = np.full((self.height, self.width, 3), (24, 26, 32), dtype=np.uint8)
            step = 40
            for x in range(0, self.width, step):
                color = (42, 46, 56) if x % (step * 4) else (58, 64, 78)
                cv2.line(grid, (x, 0), (x, self.height), color, 1)
            for y in range(0, self.height, step):
                color = (42, 46, 56) if y % (step * 4) else (58, 64, 78)
                cv2.line(grid, (0, y), (self.width, y), color, 1)
            self._grid_cache = grid
        return self._grid_cache.copy()

    def render_backdrop(
        self, mode: BackgroundMode, camera_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Create the base background frame for the active mode."""
        if mode == BackgroundMode.CAMERA and camera_frame is not None:
            if camera_frame.shape[:2] != (self.height, self.width):
                return cv2.resize(camera_frame, (self.width, self.height))
            return camera_frame.copy()
        if mode == BackgroundMode.WHITEBOARD:
            return np.full((self.height, self.width, 3), (248, 249, 252), dtype=np.uint8)
        if mode == BackgroundMode.GRID:
            return self._get_grid_backdrop()
        return np.full((self.height, self.width, 3), (20, 22, 27), dtype=np.uint8)

    def composite(
        self,
        mode: BackgroundMode,
        camera_frame: Optional[np.ndarray] = None,
        preview_shape: Optional[Tuple[ToolType, Point2D, Point2D, BGRColor, int]] = None,
    ) -> np.ndarray:
        """Composite the persistent strokes and optional shape preview onto the backdrop."""
        output = self.render_backdrop(mode, camera_frame)

        alpha_norm = self._alpha_layer.astype(np.float32) / 255.0
        alpha_3 = alpha_norm[:, :, None]
        blended = (
            output.astype(np.float32) * (1.0 - alpha_3)
            + self._color_layer.astype(np.float32) * alpha_3
        )
        output = np.clip(blended, 0, 255).astype(np.uint8)

        if preview_shape is not None:
            tool, start, end, color, thickness = preview_shape
            self.draw_shape(output, None, tool, start, end, color, thickness)

        return output

    def export_png(
        self,
        mode: BackgroundMode,
        camera_frame: Optional[np.ndarray] = None,
        transparent: bool = False,
    ) -> Path:
        """Export the current canvas artwork to a timestamped PNG file."""
        self.config.export_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        if transparent:
            out_path = self.config.export_dir / f"aircanvas_layer_{timestamp}.png"
            bgra = cv2.cvtColor(self._color_layer, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = self._alpha_layer
            cv2.imwrite(str(out_path), bgra)
            return out_path

        out_path = self.config.export_dir / f"aircanvas_{timestamp}.png"
        rendered = self.composite(mode=mode, camera_frame=camera_frame)
        cv2.imwrite(str(out_path), rendered)
        return out_path
