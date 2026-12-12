"""Hand tracking and gesture classification built on MediaPipe Hands."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .config import GestureState, TrackingConfig

Point2D = Tuple[int, int]


@dataclass(frozen=True)
class HandObservation:
    """Structured hand tracking result in pixel coordinates."""

    landmarks_px: Tuple[Point2D, ...]
    fingers_up: Dict[str, bool]
    index_tip: Point2D
    middle_tip: Point2D
    thumb_tip: Point2D
    palm_center: Point2D
    pinch_distance: float
    raw_landmarks: Any = None


class GestureRecognizer:
    """Classifies hand landmarks into stable, debounced interaction states."""

    def __init__(self, debounce_frames: int = 2) -> None:
        self._history: Deque[GestureState] = deque(maxlen=max(1, debounce_frames))
        self._stable_state: GestureState = GestureState.NONE

    def reset(self) -> None:
        """Clear temporal gesture history."""
        self._history.clear()
        self._stable_state = GestureState.NONE

    @staticmethod
    def detect_fingers(landmarks_px: Sequence[Point2D]) -> Dict[str, bool]:
        """Determine which fingers are extended from 21 pixel landmarks.

        Uses orientation-robust distance checks for the thumb and joint-height
        comparisons scaled to palm size for the four fingers.
        """
        if len(landmarks_px) < 21:
            raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks_px)}.")

        wrist = landmarks_px[0]
        middle_mcp = landmarks_px[9]
        pinky_mcp = landmarks_px[17]
        hand_scale = max(20.0, math.hypot(middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1]))
        margin = hand_scale * 0.06

        # Thumb: compare tip-to-pinky-MCP distance vs IP-to-pinky-MCP distance.
        thumb_tip_dist = math.hypot(
            landmarks_px[4][0] - pinky_mcp[0],
            landmarks_px[4][1] - pinky_mcp[1],
        )
        thumb_ip_dist = math.hypot(
            landmarks_px[3][0] - pinky_mcp[0],
            landmarks_px[3][1] - pinky_mcp[1],
        )
        thumb_up = thumb_tip_dist > thumb_ip_dist + hand_scale * 0.12

        return {
            "thumb": thumb_up,
            "index": landmarks_px[8][1] < landmarks_px[6][1] - margin,
            "middle": landmarks_px[12][1] < landmarks_px[10][1] - margin,
            "ring": landmarks_px[16][1] < landmarks_px[14][1] - margin,
            "pinky": landmarks_px[20][1] < landmarks_px[18][1] - margin,
        }

    @staticmethod
    def classify_fingers(fingers_up: Dict[str, bool]) -> GestureState:
        """Map finger extension states to an AirCanvas interaction mode."""
        idx = fingers_up["index"]
        mid = fingers_up["middle"]
        ring = fingers_up["ring"]
        pinky = fingers_up["pinky"]

        if idx and mid and ring and pinky:
            return GestureState.ERASE
        if idx and mid and not ring and not pinky:
            return GestureState.HOVER
        if idx and not mid and not ring and not pinky:
            return GestureState.DRAW
        return GestureState.IDLE

    def update(self, landmarks_px: Optional[Sequence[Point2D]]) -> Tuple[GestureState, Optional[HandObservation]]:
        """Update recognizer with the current frame's landmarks and return debounced state."""
        if landmarks_px is None:
            self._history.clear()
            self._stable_state = GestureState.NONE
            return self._stable_state, None

        fingers = self.detect_fingers(landmarks_px)
        raw_state = self.classify_fingers(fingers)
        self._history.append(raw_state)

        if len(self._history) == self._history.maxlen and len(set(self._history)) == 1:
            self._stable_state = raw_state
        elif self._stable_state == GestureState.NONE:
            self._stable_state = raw_state

        thumb_tip = landmarks_px[4]
        index_tip = landmarks_px[8]
        middle_tip = landmarks_px[12]
        pinch_dist = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])

        palm_indices = (0, 5, 9, 13, 17)
        palm_x = int(sum(landmarks_px[i][0] for i in palm_indices) / len(palm_indices))
        palm_y = int(sum(landmarks_px[i][1] for i in palm_indices) / len(palm_indices))

        observation = HandObservation(
            landmarks_px=tuple((int(p[0]), int(p[1])) for p in landmarks_px),
            fingers_up=fingers,
            index_tip=(int(index_tip[0]), int(index_tip[1])),
            middle_tip=(int(middle_tip[0]), int(middle_tip[1])),
            thumb_tip=(int(thumb_tip[0]), int(thumb_tip[1])),
            palm_center=(palm_x, palm_y),
            pinch_distance=pinch_dist,
        )
        return self._stable_state, observation


class HandTracker:
    """Manages the MediaPipe Hands pipeline lifecycle and frame processing."""

    def __init__(self, config: TrackingConfig) -> None:
        self._config = config
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_num_hands,
            model_complexity=config.model_complexity,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._recognizer = GestureRecognizer(debounce_frames=config.gesture_debounce_frames)

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release MediaPipe graph resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def process(
        self, frame_bgr: np.ndarray, draw_landmarks: bool = True
    ) -> Tuple[GestureState, Optional[HandObservation]]:
        """Run hand landmark detection on a BGR frame and return gesture state."""
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return self._recognizer.update(None)

        hand_lms = results.multi_hand_landmarks[0]
        landmarks_px: List[Point2D] = [
            (
                int(min(max(lm.x * width, 0), width - 1)),
                int(min(max(lm.y * height, 0), height - 1)),
            )
            for lm in hand_lms.landmark
        ]

        if draw_landmarks:
            self._mp_draw.draw_landmarks(
                frame_bgr,
                hand_lms,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )

        state, obs = self._recognizer.update(landmarks_px)
        if obs is not None:
            obs = HandObservation(
                landmarks_px=obs.landmarks_px,
                fingers_up=obs.fingers_up,
                index_tip=obs.index_tip,
                middle_tip=obs.middle_tip,
                thumb_tip=obs.thumb_tip,
                palm_center=obs.palm_center,
                pinch_distance=obs.pinch_distance,
                raw_landmarks=hand_lms,
            )
        return state, obs
