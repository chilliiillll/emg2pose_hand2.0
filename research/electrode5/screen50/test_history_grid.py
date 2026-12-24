import unittest

from history_grid import first_frame, signal_slice


class HistoryGrid(unittest.TestCase):
    def test_paired_windows(self):
        self.assertEqual(first_frame(400), 0)
        self.assertEqual(first_frame(1792), 70)
        for start in (0, 3121):
            for history in (400, 1792):
                window = signal_slice(start, 70, history, 4097)
                self.assertGreaterEqual(window.start, start)
                self.assertEqual(window.start + history, start + 1800)
                self.assertEqual(window.stop, start + 1800 + 4096 * 20)

    def test_short_history(self):
        with self.assertRaises(ValueError):
            signal_slice(100, 69, 1792, 2)


if __name__ == "__main__":
    unittest.main()
