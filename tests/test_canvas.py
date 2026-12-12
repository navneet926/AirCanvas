"""Unit tests for the DrawingCanvas engine."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air_canvas.canvas import DrawingCanvas
from air_canvas.config import BackgroundMode, CanvasConfig, ToolType


class TestDrawingCanvas(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.config = CanvasConfig(export_dir=Path(self.tmp_dir.name))
        self.canvas = DrawingCanvas(320, 240, self.config)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_draw_and_undo_redo(self) -> None:
        self.canvas.push_undo_snapshot()
        self.canvas.draw_segment((20, 20), (100, 100), (0, 255, 0), thickness=6)
        self.assertTrue(np.any(self.canvas._alpha_layer > 0))
        self.assertTrue(self.canvas.can_undo)

        self.assertTrue(self.canvas.undo())
        self.assertFalse(np.any(self.canvas._alpha_layer > 0))
        self.assertTrue(self.canvas.can_redo)

        self.assertTrue(self.canvas.redo())
        self.assertTrue(np.any(self.canvas._alpha_layer > 0))

    def test_erase_removes_pixels(self) -> None:
        self.canvas.push_undo_snapshot()
        self.canvas.draw_segment((50, 50), (150, 50), (255, 0, 0), thickness=8)
        self.assertGreater(self.canvas._alpha_layer[50, 100], 0)

        self.canvas.erase_segment((50, 50), (150, 50), thickness=8)
        self.assertEqual(self.canvas._alpha_layer[50, 100], 0)

    def test_commit_shape_and_clear_is_undoable(self) -> None:
        self.canvas.commit_shape(ToolType.RECTANGLE, (30, 30), (120, 110), (255, 255, 0), 4)
        self.assertGreater(np.count_nonzero(self.canvas._alpha_layer), 0)

        self.canvas.clear()
        self.assertEqual(np.count_nonzero(self.canvas._alpha_layer), 0)

        self.assertTrue(self.canvas.undo())
        self.assertGreater(np.count_nonzero(self.canvas._alpha_layer), 0)

    def test_export_png_creates_files(self) -> None:
        self.canvas.draw_segment((10, 10), (90, 90), (0, 180, 255), thickness=5)
        out_opaque = self.canvas.export_png(BackgroundMode.DARK)
        out_transparent = self.canvas.export_png(BackgroundMode.DARK, transparent=True)
        self.assertTrue(out_opaque.exists())
        self.assertTrue(out_transparent.exists())
        self.assertGreater(out_opaque.stat().st_size, 0)
        self.assertGreater(out_transparent.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
