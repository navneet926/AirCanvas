# AirCanvas Studio

[![CI](https://github.com/navneet926/AirCanvas/actions/workflows/ci.yml/badge.svg)](https://github.com/navneet926/AirCanvas/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-blue)](https://github.com/navneet926/AirCanvas/releases)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AirCanvas Studio** is a real-time, touchless computer-vision drawing studio powered by **OpenCV** and **MediaPipe Hands**. Point your index finger in front of a standard webcam to sketch freehand strokes, draw geometric shapes, switch colors via hover-dwell gestures, erase with an open palm, undo/redo mistakes, and export artwork to PNG.

<div align="center">

![AirCanvas Studio Preview](assets/preview.png)

</div>

---

## Key Features

- **Jitter-Free Tracking (`OneEuroFilter2D`)**: Adaptive 1-Euro low-pass filtering eliminates webcam landmark jitter at slow speeds without introducing lag during rapid strokes.
- **Debounced Gesture Recognition**: Reliable hand-state machine distinguishing **Draw**, **Select (Hover)**, **Erase**, and **Pause** modes with multi-frame debouncing to prevent accidental flickers.
- **Rich Toolset & Live Shape Previews**:
  - **Brush** (anti-aliased freehand strokes)
  - **Glow / Highlighter** (semi-transparent alpha compositing)
  - **Line, Rectangle, and Circle** (live rubber-band preview committed on gesture release)
  - **Eraser** (selectable tool or instant open-palm gesture)
- **Undo / Redo History Stack**: Up to 25 canvas snapshots — even accidental `Clear` actions can be undone.
- **Multi-Backdrop Studio Views**: Toggle seamlessly between **Camera AR**, **Dark Board**, **Whiteboard**, and **Dark Grid**, or launch `--split-view` for a dedicated secondary whiteboard window.
- **Touchless Toolbar & HUD**: Translucent top toolbar with hover-dwell progress indicators, live status bar, FPS counter, toast notifications, and an interactive `[H]` help overlay.
- **One-Click PNG Export**: Save composited scenes or transparent layers to `exports/` with timestamped filenames.

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam Frame (OpenCV)"] --> Tracker["HandTracker (MediaPipe Hands)"]
    Tracker --> Gestures["GestureRecognizer (Debounced States)"]
    Tracker --> Smoother["OneEuroFilter2D (Adaptive Smoothing)"]
    Gestures --> App["AirCanvasApp (Interaction Controller)"]
    Smoother --> App
    App --> UI["ToolbarUI (Hit-Testing & HUD)"]
    App --> Canvas["DrawingCanvas (Alpha Layers & Undo Stack)"]
    Canvas --> Display["Composited Studio Window / PNG Export"]
    UI --> Display
```

---

## Hand Gesture Controls

| Gesture | Fingers Extended | Action |
| :--- | :--- | :--- |
| **Point** | Index finger only | Draw active brush / highlighter / shape |
| **Peace / Two Fingers** | Index + Middle fingers | Hover cursor & hold (`0.45s`) over toolbar buttons to select |
| **Open Palm** | Four / Five fingers | Dynamic eraser brush |
| **Closed Fist** | Zero fingers (or thumb only) | Lift pen / pause drawing cleanly |

---

## Keyboard Shortcuts

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| `1` – `6` | Switch color swatch | `[` / `]` | Decrease / increase brush size |
| `Z` / `Ctrl+Z` | Undo last edit | `Y` | Redo |
| `C` | Clear canvas (undoable) | `B` | Cycle backdrop mode |
| `S` | Save PNG to `exports/` | `L` | Toggle hand landmark overlay |
| `Space` | Show / hide HUD | `H` | Toggle in-app help overlay |
| `Q` / `Esc` | Quit application | | |

---

## Installation

> **Note:** MediaPipe `0.10.x` requires **Python 3.10 – 3.11** on Windows/macOS/Linux.

```bash
# 1. Clone the repository
git clone https://github.com/navneet926/AirCanvas.git
cd AirCanvas

# 2. Create and activate a Python 3.11 virtual environment
python -m venv venv311
# Windows (PowerShell):
.\venv311\Scripts\Activate.ps1
# macOS / Linux:
# source venv311/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

Run the main entry point:

```bash
python air-canvas.py
```

### CLI Options

```bash
python air-canvas.py --help
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--camera` | `0` | Webcam device index |
| `--width` / `--height` | `1280` / `720` | Capture resolution in pixels |
| `--bg` | `camera` | Initial backdrop (`camera`, `dark`, `whiteboard`, `grid`) |
| `--split-view` | `False` | Open a secondary clean whiteboard window alongside AR view |
| `--no-landmarks` | `False` | Hide MediaPipe skeleton overlay on startup |
| `--no-hud` | `False` | Hide toolbar and status bar on startup |
| `--no-mirror` | `False` | Disable horizontal mirror flip |
| `--output-dir` | `exports` | Output folder for saved PNG artwork |

Example — launch on a dark studio grid with a separate whiteboard window:

```bash
python air-canvas.py --bg grid --split-view
```

---

## Project Structure

```text
AirCanvas/
├── air-canvas.py              # CLI entry point
├── pyproject.toml             # Project metadata and packaging configuration
├── requirements.txt           # Runtime dependencies
├── LICENSE                    # MIT License
├── CONTRIBUTING.md            # Contribution guidelines
├── .github/workflows/ci.yml   # Automated unit test workflow
├── src/
│   └── air_canvas/
│       ├── __init__.py        # Package metadata
│       ├── app.py             # Main application loop and interaction controller
│       ├── canvas.py          # Alpha-layered drawing engine, undo/redo, PNG export
│       ├── config.py          # Dataclasses, color palette, and defaults
│       ├── gestures.py        # MediaPipe Hands wrapper and debounced gesture classifier
│       ├── smoothing.py       # 1-Euro adaptive low-pass filters
│       └── ui.py              # Translucent HUD, responsive toolbar, and help overlay
└── tests/
    ├── test_canvas.py         # Canvas strokes, shapes, undo/redo, and export tests
    ├── test_gestures.py       # Finger detection and gesture debouncing tests
    ├── test_smoothing.py      # 1-Euro filter noise-reduction and reset tests
    └── test_ui.py             # Toolbar layout bounds and hit-testing tests
```

---

## Running Tests

The test suite uses Python's built-in `unittest` framework and runs headlessly without requiring a physical webcam:

```bash
python -m unittest discover -s tests -v
```

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
