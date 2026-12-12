"""Unit tests for One-Euro signal smoothing filters."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from air_canvas.smoothing import OneEuroFilter1D, OneEuroFilter2D


class TestOneEuroFilter(unittest.TestCase):
    def test_first_sample_passthrough(self) -> None:
        flt = OneEuroFilter1D()
        self.assertEqual(flt.filter(125.0, 0.0), 125.0)

    def test_jitter_reduction_on_constant_signal_with_noise(self) -> None:
        flt = OneEuroFilter1D(min_cutoff=1.0, beta=0.01)
        noisy = [100.0 + (8.0 if i % 2 == 0 else -8.0) for i in range(40)]
        outputs = [flt.filter(val, i * (1.0 / 30.0)) for i, val in enumerate(noisy)]
        tail = outputs[10:]
        spread = max(tail) - min(tail)
        self.assertLess(spread, 6.0)

    def test_2d_reset_eliminates_previous_history(self) -> None:
        flt = OneEuroFilter2D()
        flt.filter((10.0, 20.0), 0.0)
        flt.filter((15.0, 25.0), 0.03)
        flt.reset()
        self.assertEqual(flt.filter((500.0, 400.0), 1.0), (500, 400))

    def test_invalid_cutoff_raises(self) -> None:
        with self.assertRaises(ValueError):
            OneEuroFilter1D(min_cutoff=0.0)


if __name__ == "__main__":
    unittest.main()
