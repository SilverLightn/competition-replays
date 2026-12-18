from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pack import baseline, best_layouts, read_layouts, verify_layout, write_layouts


class PackingTest(unittest.TestCase):
    def test_upright_tree_has_unit_side(self):
        self.assertAlmostEqual(verify_layout(baseline(1)), 1.0)

    def test_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Overlap"):
            verify_layout(np.zeros((2, 3)))

    def test_round_trip_preserves_feasible_improvements(self):
        layouts, baseline_sides = best_layouts(12)
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "submission.csv"
            write_layouts(path, layouts)
            restored = read_layouts(path, 12)
            actual = [verify_layout(layout) for layout in restored]
        self.assertEqual(list(map(len, restored)), list(range(1, 13)))
        self.assertTrue(np.all(actual <= baseline_sides + 1e-8))
        self.assertLess(actual[-1], baseline_sides[-1])


if __name__ == "__main__":
    unittest.main()
