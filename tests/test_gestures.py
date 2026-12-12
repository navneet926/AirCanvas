"""Unit tests for hand gesture recognition and debouncing."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air_canvas.config import GestureState
from air_canvas.gestures import GestureRecognizer


def make_hand_landmarks(
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    thumb_up: bool = False,
) -> list[tuple[int, int]]:
    """Build synthetic 21-point hand landmarks in pixel space (y increases downward)."""
    pts = [(200, 400) for _ in range(21)]
    pts[0] = (200, 420)  # wrist
    pts[9] = (200, 300)  # middle_mcp -> hand_scale = 120
    pts[17] = (240, 310)  # pinky_mcp

    # Thumb
    pts[3] = (180, 350)
    pts[4] = (100, 310) if thumb_up else (210, 330)

    # Index (6=PIP, 8=TIP)
    pts[6] = (170, 240)
    pts[8] = (170, 150) if index_up else (170, 290)

    # Middle (10=PIP, 12=TIP)
    pts[10] = (200, 235)
    pts[12] = (200, 140) if middle_up else (200, 285)

    # Ring (14=PIP, 16=TIP)
    pts[14] = (225, 245)
    pts[16] = (225, 160) if ring_up else (225, 295)

    # Pinky (18=PIP, 20=TIP)
    pts[18] = (250, 260)
    pts[20] = (250, 185) if pinky_up else (250, 305)
    return pts


class TestGestureRecognizer(unittest.TestCase):
    def test_draw_gesture_index_only(self) -> None:
        lms = make_hand_landmarks(index_up=True)
        fingers = GestureRecognizer.detect_fingers(lms)
        self.assertTrue(fingers["index"])
        self.assertFalse(fingers["middle"])
        self.assertEqual(GestureRecognizer.classify_fingers(fingers), GestureState.DRAW)

    def test_hover_gesture_index_and_middle(self) -> None:
        lms = make_hand_landmarks(index_up=True, middle_up=True)
        fingers = GestureRecognizer.detect_fingers(lms)
        self.assertEqual(GestureRecognizer.classify_fingers(fingers), GestureState.HOVER)

    def test_erase_gesture_open_palm(self) -> None:
        lms = make_hand_landmarks(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        fingers = GestureRecognizer.detect_fingers(lms)
        self.assertEqual(GestureRecognizer.classify_fingers(fingers), GestureState.ERASE)

    def test_idle_gesture_fist(self) -> None:
        lms = make_hand_landmarks()
        fingers = GestureRecognizer.detect_fingers(lms)
        self.assertEqual(GestureRecognizer.classify_fingers(fingers), GestureState.IDLE)

    def test_debounce_prevents_single_frame_flicker(self) -> None:
        rec = GestureRecognizer(debounce_frames=2)
        draw_lms = make_hand_landmarks(index_up=True)
        hover_lms = make_hand_landmarks(index_up=True, middle_up=True)

        state, _ = rec.update(draw_lms)
        self.assertEqual(state, GestureState.DRAW)

        state, _ = rec.update(draw_lms)
        self.assertEqual(state, GestureState.DRAW)

        # Single frame flicker to HOVER should stay DRAW
        state, _ = rec.update(hover_lms)
        self.assertEqual(state, GestureState.DRAW)

        # Second consecutive HOVER frame confirms transition
        state, _ = rec.update(hover_lms)
        self.assertEqual(state, GestureState.HOVER)


if __name__ == "__main__":
    unittest.main()
