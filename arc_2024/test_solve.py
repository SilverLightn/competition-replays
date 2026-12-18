import unittest

import numpy as np

from solve import Rule, grid, identity, infer_palette, is_correct, rules_for, solve


class ProgramSearchTest(unittest.TestCase):
    def test_palette_must_agree_across_demonstrations(self):
        rule = Rule("identity", identity)
        first = (grid([[2, 0]]), grid([[7, 0]]))
        consistent = (grid([[0, 2]]), grid([[0, 7]]))
        inconsistent = (grid([[0, 2]]), grid([[0, 6]]))
        lookup = infer_palette(rule, [first, consistent])
        np.testing.assert_array_equal(lookup[[0, 2, 9]], [0, 7, 9])
        self.assertIsNone(infer_palette(rule, [first, inconsistent]))

    def test_crop_and_rotate_fit_unseen_grid(self):
        source = grid([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0]])
        expected = grid([[3, 6], [2, 5], [1, 4]])
        other = grid([[0, 0, 0, 0, 0, 0],
                      [0, 0, 1, 2, 3, 0],
                      [0, 0, 4, 5, 6, 0],
                      [0, 0, 0, 0, 0, 0]])
        demos = [(source, expected), (other, expected)]
        query = grid([[0, 0, 0, 0, 0], [0, 4, 2, 3, 0], [0, 1, 5, 6, 0]])
        actual = grid([[3, 6], [2, 5], [4, 1]])
        basic, extended = rules_for(demos)
        self.assertFalse(is_correct(solve(demos, [query], basic), [actual], 2))
        self.assertTrue(is_correct(solve(demos, [query], basic + extended), [actual], 2))

    def test_task_requires_every_grid(self):
        first, second = grid([[1]]), grid([[2]])
        guesses = [("one", [first, first]), ("two", [second, second])]
        self.assertFalse(is_correct(guesses, [first, second], 1))
        self.assertTrue(is_correct(guesses, [first, second], 2))

    def test_cells_are_validated_before_the_uint8_conversion(self):
        for invalid in ([[256]], [[-1]], [[0.5]]):
            with self.assertRaises(ValueError):
                grid(invalid)


if __name__ == "__main__":
    unittest.main()
