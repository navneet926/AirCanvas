# Contributing to AirCanvas Studio

Thank you for your interest in improving AirCanvas Studio!

## Development Setup

1. Ensure Python **3.11** is installed.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv311
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the unit test suite before and after your changes:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Guidelines

- Keep modules focused and decoupled (`gestures.py` for tracking, `canvas.py` for rendering/history, `ui.py` for HUD layout, `app.py` for orchestration).
- Add unit tests in `tests/` for any new gesture rules, filters, canvas tools, or UI interactions.
- Avoid introducing webcam-hardware dependencies inside unit tests so CI remains deterministic.
