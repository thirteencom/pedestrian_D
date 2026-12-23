"""计数边界和热力累加回归检查：python -m unittest test_tracking_utils.py。"""
import unittest
import numpy as np
from main import LineCounter, accumulate_heat


class CountingTests(unittest.TestCase):
    def counter(self):
        return LineCounter((100, 50), (100, 150), deadband=5, cooldown=10, max_gap=5)

    def test_segment_and_direction(self):
        c = self.counter()
        self.assertIsNone(c.update(1, (80, 100), 0))
        self.assertEqual(c.update(1, (120, 100), 1)["direction"], "IN")
        self.assertEqual((c.count_in, c.count_out), (1, 0))
        for y in (30, 170):
            c = self.counter()
            c.update(1, (80, y), 0)
            self.assertIsNone(c.update(1, (120, y), 1))

    def test_deadband_does_not_count_jitter(self):
        c = self.counter()
        for frame, x in enumerate((80, 97, 100, 103, 99, 102)):
            self.assertIsNone(c.update(1, (x, 100), frame))
        self.assertEqual(c.update(1, (120, 100), 6)["direction"], "IN")

    def test_return_crossing_after_cooldown(self):
        c = self.counter()
        c.update(1, (80, 100), 0)
        c.update(1, (120, 100), 1)
        for frame in range(2, 12):
            c.update(1, (120, 100), frame)
        self.assertEqual(c.update(1, (80, 100), 12)["direction"], "OUT")
        self.assertEqual((c.count_in, c.count_out), (1, 1))

    def test_cooldown_and_observation_gap(self):
        c = self.counter()
        c.update(1, (80, 100), 0)
        c.update(1, (120, 100), 1)
        self.assertIsNone(c.update(1, (80, 100), 2))
        c.update(2, (80, 100), 0)
        self.assertIsNone(c.update(2, (120, 100), 20))

    def test_independent_ids(self):
        c = self.counter()
        for tid in (1, 2):
            c.update(tid, (80, 100), 0)
            c.update(tid, (120, 100), 1)
        self.assertEqual(c.count_in, 2)

    def test_diagonal_segment(self):
        c = LineCounter((0, 0), (100, 100), deadband=1)
        c.update(1, (40, 60), 0)
        self.assertEqual(c.update(1, (60, 40), 1)["direction"], "IN")

    def test_path_around_endpoint_inside_deadband(self):
        c = self.counter()
        path = [(80, 100), (99, 100), (99, 170), (120, 170)]
        for frame, point in enumerate(path):
            self.assertIsNone(c.update(1, point, frame))
        self.assertEqual(c.count_in, 0)

    def test_exactly_on_line_then_cross_or_leave_at_endpoint(self):
        c = self.counter()
        c.update(1, (80, 100), 0)
        c.update(1, (100, 100), 1)
        self.assertEqual(c.update(1, (120, 100), 2)["direction"], "IN")
        c = self.counter()
        for frame, point in enumerate([(80, 100), (100, 100), (100, 170), (120, 170)]):
            self.assertIsNone(c.update(1, point, frame))

    def test_heat_accumulates_and_clips_edges(self):
        heat = np.zeros((20, 20), np.float32)
        for _ in range(3):
            accumulate_heat(heat, (10, 10))
        self.assertEqual(heat[10, 10], 3)
        self.assertEqual(heat[0, 0], 0)
        accumulate_heat(heat, (0, 0))
        self.assertEqual(heat[0, 0], 1)
        accumulate_heat(heat, (100, 100))
        self.assertEqual(heat.max(), 3)


if __name__ == "__main__":
    unittest.main()
