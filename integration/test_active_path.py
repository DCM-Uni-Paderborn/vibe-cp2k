"""Active projectors at orbital permutations and degeneracies."""

import unittest

import numpy as np

from vibe_cp2k.active_path import _match, _seed


class ActiveTests(unittest.TestCase):
    def test_permutation_with_internal_rotation(self):
        s = np.eye(5)[[2, 0, 4]]
        filled = np.array([True, False, True, False, False])
        theta = 0.78
        u = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        s[:2] = u @ s[:2]
        ids, score = _match(s, filled, 2, 0.7)
        np.testing.assert_array_equal(ids, [0, 2, 4])
        self.assertAlmostEqual(score, 1.0)
        s[2] = np.array([0.0, 0.7071, 0.0, 0.0, 0.7071])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            _match(s, filled, 2, 0.7)
        s[2] = [0.0, 0.0, 0.0, 0.0, 0.4]
        with self.assertRaisesRegex(ValueError, "Unreliable"):
            _match(s, filled, 2, 0.7)

    def test_spin_selection(self):
        ids = _seed(None, [2, 1], [4, 4])
        np.testing.assert_array_equal(ids, [[0, 1, 2], [0, 1, 2]])
        ids = _seed("2 3 | 2 4", [2, 1], [4, 4])
        np.testing.assert_array_equal(ids, [[1, 2], [1, 3]])
        for bad in ("1 1", "1 2 | 3", "1 5"):
            with self.assertRaises(ValueError):
                _seed(bad, [2, 1], [4, 4])
