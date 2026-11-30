import unittest

import numpy as np

from round11_floor_events import bracket, extract_witnesses


class TemporalWitness(unittest.TestCase):
    def test_brackets_preserve_pose_clock_and_handle_equal_headers(self):
        lo, hi = bracket(
            [10, 11, 11, 40],
            [0, 2, 3, 4],
            [10, 11, 39, 40],
            [10, 11, 11, 40],
            [0, 3, 3, 4],
        )
        np.testing.assert_array_equal(lo, [0, 2, 2, 3])
        np.testing.assert_array_equal(hi, [2, 3, 3, 4])
        with self.assertRaises(ValueError):
            bracket([10, 11, 11, 40], [0, 2, 3, 4], [11], [11], [2])

    def test_exact_floor_is_safe_and_each_failing_sample_has_one_witness(self):
        data = dict(
            distances_m=np.array([[0.02, 0.005], [0.001, 0.004], [0.02, 0.002]]),
            nearest_cells=np.arange(18).reshape(3, 2, 3),
        )
        frames, links, cells = extract_witnesses(data)
        np.testing.assert_array_equal(frames, [1, 2])
        np.testing.assert_array_equal(links, [0, 1])
        np.testing.assert_array_equal(cells, [[6, 7, 8], [15, 16, 17]])


if __name__ == "__main__":
    unittest.main()
