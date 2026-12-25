"""Reference calculations that do not depend on a CP2K installation."""

import unittest
from itertools import product

import numpy as np

from vibe_cp2k.dynamics import image, rdf, statistics, stiffness, transport, unwrap
from vibe_cp2k.forcefield import lj_row
from vibe_cp2k.history import contributions


class DynamicsTests(unittest.TestCase):
    def test_diffusion_blocks_and_tensor(self):
        rng = np.random.default_rng(108)
        x = np.cumsum(rng.normal(size=(1024, 5, 3)), axis=0)
        x[:, :, 2] = x[:, :, 0] * 0.5
        fit = transport(x, np.arange(len(x)), fit=(3, 24))
        tensor = np.array(fit["D_tensor_m2_s"])
        self.assertAlmostEqual(tensor.trace() / 3, fit["D_3d_m2_s"], places=14)
        self.assertAlmostEqual(tensor[0, 2], tensor[0, 0] / 2, places=14)
        self.assertAlmostEqual(tensor[2, 2], tensor[0, 0] / 4, places=14)
        blocks = np.array_split(x, 10)
        values = []
        for block in blocks:
            ms = [np.mean(np.sum((block[k:] - block[:-k]) ** 2, axis=-1)) for k in range(3, 25)]
            values.append(np.polyfit(np.arange(3, 25), ms, 1)[0] * 1.0e-5 / 6)
        np.testing.assert_allclose(fit["D_block_values_m2_s"], values, atol=1.0e-15)
        self.assertAlmostEqual(
            fit["D_block_se_m2_s"], np.std(values, ddof=1) / np.sqrt(len(values)), places=14
        )
        self.assertIsNone(transport(x[:100], np.arange(100), fit=(3, 24))["D_block_se_m2_s"])

    def test_intermolecular_rdf_and_centers(self):
        from vibe_cp2k.analysis import centers, groups
        from vibe_cp2k.forcefield import check_bonds

        xyz = np.zeros((1, 4, 3))
        xyz[0, :, 0] = [9.9, 0.3, 4, 4.4]
        box = np.eye(3) * 10
        ids = groups("1 2 | 3-4", 4)
        np.testing.assert_array_equal(ids, groups("size 2", 4))
        flag = [True, False, True, False]
        partner = np.logical_not(flag)
        hist = rdf(xyz, [box], flag, partner, 5, 5, ids)
        self.assertEqual(hist["coordination"][0], 0)
        self.assertEqual(hist["coordination"][-1], 1)
        com, v = centers(xyz, np.ones_like(xyz), [box], [True] * 3, ids, np.array([3, 1, 3, 1]))
        np.testing.assert_allclose(com[0, :, 0], [10, 4.1])
        np.testing.assert_allclose(v, 1)
        check_bonds([(0, 1)], xyz[0], box, "XYZ")
        with self.assertRaises(ValueError):
            check_bonds([(0, 1)], xyz[0], box, "NONE")
        with self.assertRaises(ValueError):
            groups("1 2 | 2-4", 4)

    def test_vacf_integral(self):
        from vibe_cp2k.dynamics import transport

        x = np.zeros((6, 2, 3))
        t = np.arange(6) * 0.5
        r = transport(x, t, np.ones_like(x))
        np.testing.assert_allclose(r["D_vacf_m2_s"], t * 1.0e-5)
        self.assertNotIn("D_vacf_m2_s", transport(x, t))

    def test_wrapping(self):
        box = np.array([[4.0, 0, 0], [3.6, 2.0, 0], [0, 0, 6.0]])
        delta = np.array([[3.7, 1.0, 1.1], [-5.7, 6.0, 2.0]])
        for flags in [(True, True, True), (True, False, True)]:
            nearest = image(delta, box, flags)
            exact = np.min(
                [
                    np.linalg.norm(delta - (np.array(d) * flags) @ box, axis=1)
                    for d in product(range(-7, 8), repeat=3)
                ],
                axis=0,
            )
            np.testing.assert_allclose(np.linalg.norm(nearest, axis=1), exact)
        x = np.zeros((3, 1, 3))
        x[:, 0, 0] = [9, 1, 3]
        cells = np.tile(np.eye(3) * 10, (3, 1, 1))
        np.testing.assert_allclose(unwrap(x, cells, [True] * 3)[:, 0, 0], [9, 11, 13])
        x[2, 0, 0] = 6
        with self.assertRaises(ValueError):
            unwrap(x, cells, [True] * 3)

    def test_rdf(self):
        x = [[[0, 0, 0], [9, 0, 0], [4, 0, 0]]]
        cell = [np.eye(3) * 10]
        for a, b, norm, count in [([1, 1, 0], [1, 1, 0], 1, 1), ([1, 0, 0], [0, 1, 1], 0.5, 1)]:
            data = rdf(x, cell, a, b, 2, 4)
            self.assertAlmostEqual(data["coordination"][0], count)
            self.assertAlmostEqual(data["g_r"][0], norm * 1000 / (4 * np.pi * 8 / 3))
        with self.assertRaises(ValueError):
            rdf(x, cell, [1, 1, 0], [1, 1, 0], 5, 5.1)

    def test_all_origins(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(27, 5, 3)).cumsum(axis=0)
        v = rng.normal(size=x.shape)
        times = np.arange(len(x)) * 0.25
        data = transport(x, times, v)
        for i in range(len(x)):
            dx = x[i:] - x[: len(x) - i]
            self.assertAlmostEqual(data["msd_A2"][i], (dx**2).sum(axis=-1).mean())
            self.assertAlmostEqual(
                data["vacf_A2_fs2"][i], (v[i:] * v[: len(x) - i]).sum(axis=-1).mean()
            )
        with self.assertRaises(ValueError):
            transport(x, times**2)
        with self.assertRaises(ValueError):
            transport(x, times, fit=(0, 0.2))

    def test_diffusion_units(self):
        # Orthogonal consecutive increments give exactly linear MSD at every lag.
        x = np.concatenate((np.zeros((1, 1, 3)), np.eye(3).cumsum(axis=0)[:, None, :]))
        data = transport(x, [0, 1, 2, 3], fit=(0, 3))
        self.assertAlmostEqual(data["D_3d_m2_s"], 1e-5 / 6, places=14)
        self.assertEqual(statistics(np.ones(80), True)["discard"], 0)
        self.assertLess(statistics(np.repeat([0, 1], 50))["effective_samples"], 10)

    def test_elastic(self):
        c = np.arange(36).reshape(6, 6)
        eps = np.vstack([np.eye(6), -np.eye(6)]) * 0.001
        stress = eps @ c.T + 4
        np.testing.assert_allclose(stiffness(eps, stress)["stiffness_GPa"], c, atol=1.0e-10)
        with self.assertRaises(ValueError):
            stiffness(eps[:6], stress[:6])

    def test_force_field(self):
        self.assertEqual(lj_row("Ar", 119.8, 3.405, 0), "Ar 119.8 3.405 0.0")
        with self.assertRaises(ValueError):
            lj_row("Ar", 1, 0, 1)
        with self.assertRaises(ValueError):
            lj_row("Ar", float("nan"), 1, 1)
        lines = iter(
            [
                " FIST energy contributions in kcal/mol:\n",
                " BOND = 1.2000 ANGLE = 0.5000\n",
                " TORSION = 0.1000\n",
                " ENERGY| Total FORCE_EVAL ( FIST ) energy [hartree] -0.5\n",
            ]
        )
        self.assertEqual(next(contributions(lines))["bond_kcal_mol"], 1.2)
