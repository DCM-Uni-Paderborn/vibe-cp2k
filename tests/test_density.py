"""Check the AO convention independently of optional desktop dependencies."""

import unittest
from unittest.mock import Mock

import numpy as np

from vibe_cp2k.density import add_density


class Density(unittest.TestCase):
    def test_complex_unweighted_spin_channels(self):
        c = np.array([[1.0, 1j], [1j, 1.0]]) / np.sqrt(2.0)
        point = [(c, np.array([0.75, 0.25])), (c[:1], np.array([0.0]))]
        b = Mock(manifest={})
        meta = {"n_ao": 2}
        add_density(b, "wf_4", meta, [point, point])
        self.assertEqual(meta["x_density_matrix"]["section"], "wf_4_density")
        self.assertFalse(meta["x_density_matrix"]["weighted"])
        raw = b.add_binary.call_args.args[3]
        self.assertEqual(raw.shape, (2, 2, 2, 2, 2))
        d = raw[..., 0] + 1j * raw[..., 1]
        for k in range(2):
            np.testing.assert_allclose(d[k, 0], [[0.5, -0.25j], [0.25j, 0.5]])
            np.testing.assert_array_equal(d[k, 1], np.zeros((2, 2)))

    def test_invalid_occupations(self):
        for f in ([-1.0], [float("nan")], [0.0, 1.0]):
            with self.assertRaises(ValueError):
                add_density(Mock(), "wf", {"n_ao": 1}, [[(np.ones((1, 1)), np.array(f))]])
