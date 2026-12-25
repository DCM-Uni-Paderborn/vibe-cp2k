"""Boundary-specific checks independent of a particular CP2K binary."""

import unittest
from types import SimpleNamespace

import numpy as np
from water_case import water

from vibe_cp2k.generator import build
from vibe_cp2k.partial import _PAIRS, _basis


class BoundaryTests(unittest.TestCase):
    def test_open_directions(self):
        for mesh in ("2 3 2", "0 0 0.3 1"):
            with self.assertRaisesRegex(ValueError, "nonperiodic"):
                build(water(), {"kmesh": mesh, "boundary": "XY", "box": "6 6 12"})

    def test_complex_derivatives(self):
        sh = SimpleNamespace(
            pure=True, l=2, center=0, exponents=[0.35, 0.98], coefficients=[0.8, -0.4]
        )
        wf = SimpleNamespace(shells=[sh], n_ao=5)
        lattice = np.array([[3.0, 0, 0], [1.0, 4.0, 0], [0.0, 0.0, 12.0]])
        p = np.array([[0.3, 0.5, -0.4], [2.0, -0.8, 1.0]])
        k = np.array([0.22, -0.13, 0.0])

        def basis(x):
            return _basis(x, wf, np.zeros((1, 3)), lattice, [True, True, False], True, k, True)

        values = basis(p)
        np.testing.assert_allclose(
            basis(p + lattice[0]), np.exp(2j * np.pi * k[0]) * values, atol=1e-12
        )
        self.assertLess(np.linalg.norm(basis(p + lattice[2])), 1e-12)
        for i in range(3):
            h = np.eye(3)[i] * 1e-5
            fd = (basis(p + h) - basis(p - h)) / (2e-5)
            np.testing.assert_allclose(fd[0], values[i + 1], atol=2e-9)
            for j in range(i, 3):
                np.testing.assert_allclose(fd[j + 1], values[4 + _PAIRS.index((i, j))], atol=2e-9)
