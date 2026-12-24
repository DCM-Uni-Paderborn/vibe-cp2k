"""Check the real solid harmonic convention independently of a Viewer installation."""

import unittest
from math import pi

from vibe_cp2k.gaussians import polynomials, primitive_norm


class GaussianBasis(unittest.TestCase):
    def test_addition_theorem(self):
        x, y, z = 0.23, -0.81, 0.44
        for ell in range(9):
            terms = polynomials(ell)
            self.assertEqual(len(terms), 2 * ell + 1)
            values = [sum(a * x**i * y**j * z**k for a, i, j, k in row) for row in terms]
            self.assertAlmostEqual(
                sum(v * v for v in values), (x * x + y * y + z * z) ** ell, places=13
            )
            if ell == 1:
                self.assertEqual(values, [y, z, x])
            self.assertEqual(len(polynomials(ell, False)), (ell + 1) * (ell + 2) // 2)

    def test_normalization(self):
        alpha = 0.7
        self.assertAlmostEqual(primitive_norm(0, alpha) ** 2 * (pi / (2 * alpha)) ** 1.5, 1.0)
        self.assertAlmostEqual(
            primitive_norm(1, alpha) ** 2 * (pi / (2 * alpha)) ** 1.5 / (4 * alpha), 1.0
        )
