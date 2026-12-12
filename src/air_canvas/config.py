"""Configuration dataclasses, color palettes, tool definitions, and defaults."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Tuple

BGRColor = Tuple[int, int, int]


class ToolType(str, Enum):
    """Supported drawing and editing tools."""

    BRUSH = "Brush"
    HIGHLIGHTER = "Highlighter"
    LINE = "Line"
    RECTANGLE = "Rect"
    CIRCLE = "Circle"
    ERASER = "Eraser"


class BackgroundMode(str, Enum):
    """Canvas backdrop rendering modes."""

    CAMERA = "Camera AR"
    DARK = "Dark Board"
    WHITEBOARD = "Whiteboard"
    GRID = "Dark Grid"


class GestureState(str, Enum):
    """High-level hand gesture states recognized from landmarks."""

    NONE = "No Hand"
    IDLE = "Paused"
    HOVER = "Select"
    DRAW = "Draw"
    ERASE = "Erase"


@dataclass(frozen=True)
class ColorSwatch:
    """Represents a selectable color in the toolbar."""

    name: str
    bgr: BGRColor
    shortcut: str


DEFAULT_PALETTE: Tuple[ColorSwatch, ...] = (
    ColorSwatch(name="Cyan", bgr=(255, 220, 0), shortcut="1"),
    ColorSwatch(name="Coral", bgr=(90, 90, 255), shortcut="2"),
    ColorSwatch(name="Emerald", bgr=(110, 230, 80), shortcut="3"),
    ColorSwatch(name="Amber", bgr=(40, 190, 255), shortcut="4"),
    ColorSwatch(name="Violet", bgr=(245, 110, 210), shortcut="5"),
    ColorSwatch(name="White", bgr=(245, 245, 245), shortcut="6"),
)

BRUSH_SIZES: Tuple[int, ...] = (4, 8, 14, 24)


@dataclass
class CameraConfig:
    """Camera capture settings."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True


@dataclass
class TrackingConfig:
    """MediaPipe hand tracking and landmark smoothing parameters."""

    max_num_hands: int = 1
    model_complexity: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.65
    min_cutoff: float = 1.2
    beta: float = 0.025
    d_cutoff: float = 1.0
    hover_dwell_seconds: float = 0.45
    gesture_debounce_frames: int = 2


@dataclass
class CanvasConfig:
    """Drawing canvas settings."""

    max_undo_steps: int = 25
    default_brush_size: int = 8
    eraser_multiplier: float = 3.2
    highlighter_alpha: float = 0.35
    export_dir: Path = field(default_factory=lambda: Path("exports"))


@dataclass
class AppConfig:
    """Top-level application configuration."""

    window_title: str = "AirCanvas Studio"
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    canvas: CanvasConfig = field(default_factory=CanvasConfig)
    initial_background: BackgroundMode = BackgroundMode.CAMERA
    show_hud: bool = True
    show_landmarks: bool = True
    show_help: bool = False
