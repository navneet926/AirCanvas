"""Command-line entry point for AirCanvas Studio."""

import argparse
from pathlib import Path
import sys

# Allow direct execution via `python air-canvas.py` without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from air_canvas import __version__
from air_canvas.app import AirCanvasApp
from air_canvas.config import AppConfig, BackgroundMode, CameraConfig, CanvasConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="air-canvas.py",
        description="AirCanvas Studio: Real-time gesture-controlled drawing canvas.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)."
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Capture width in pixels (default: 1280)."
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Capture height in pixels (default: 720)."
    )
    parser.add_argument(
        "--bg",
        choices=["camera", "dark", "whiteboard", "grid"],
        default="camera",
        help="Initial canvas backdrop mode (default: camera).",
    )
    parser.add_argument(
        "--split-view",
        action="store_true",
        help="Open a secondary clean whiteboard window alongside the main AR view.",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Hide MediaPipe hand skeleton overlay on startup.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Hide top toolbar and status bar on startup.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring of the webcam feed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exports"),
        help="Directory where exported PNG images are saved (default: exports).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Configure and launch AirCanvas Studio."""
    args = parse_args(argv)
    bg_map = {
        "camera": BackgroundMode.CAMERA,
        "dark": BackgroundMode.DARK,
        "whiteboard": BackgroundMode.WHITEBOARD,
        "grid": BackgroundMode.GRID,
    }
    config = AppConfig(
        camera=CameraConfig(
            device_index=args.camera,
            width=args.width,
            height=args.height,
            mirror=not args.no_mirror,
        ),
        canvas=CanvasConfig(export_dir=args.output_dir),
        initial_background=bg_map[args.bg],
        show_hud=not args.no_hud,
        show_landmarks=not args.no_landmarks,
    )
    app = AirCanvasApp(config=config, split_view=args.split_view)
    try:
        return app.run()
    except RuntimeError as exc:
        print(f"[AirCanvas Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
