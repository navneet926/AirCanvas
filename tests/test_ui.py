"""Unit tests for ToolbarUI layout and hit-testing."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air_canvas.config import GestureState
from air_canvas.ui import ToolbarUI, UIState


class TestToolbarUI(unittest.TestCase):
    def test_buttons_fit_within_frame_bounds(self) -> None:
        for width in (640, 1280):
            ui = ToolbarUI(width, 720)
            self.assertGreater(len(ui.buttons), 10)
            prev_x2 = -1
            for btn in ui.buttons:
                x1, y1, x2, y2 = btn.rect
                self.assertGreaterEqual(x1, 0)
                self.assertGreater(x1, prev_x2)
                self.assertGreaterEqual(y1, 0)
                self.assertLessEqual(x2, width)
                self.assertLessEqual(y2, ToolbarUI.TOOLBAR_HEIGHT)
                prev_x2 = x2

    def test_hit_test_returns_button_under_center(self) -> None:
        ui = ToolbarUI(1280, 720)
        first = ui.buttons[0]
        cx = (first.rect[0] + first.rect[2]) // 2
        cy = (first.rect[1] + first.rect[3]) // 2
        hit = ui.hit_test((cx, cy))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.action_id, first.action_id)

    def test_render_produces_valid_frame(self) -> None:
        ui = ToolbarUI(1280, 720)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        state = UIState(show_help=True, toast_message="Saved!", toast_until=10.0)
        out = ui.render(
            frame,
            ui_state=state,
            gesture_state=GestureState.DRAW,
            fps=30.0,
            cursor=(640, 360),
            now=1.0,
            can_undo=True,
            can_redo=False,
        )
        self.assertEqual(out.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
