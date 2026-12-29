"""Small independent limits for the experimental scientific workflows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vibe_cp2k import advice, collective, comparison, correlated, learning, populations, solid
from vibe_cp2k.experiments import run


class ScientificChecks(unittest.TestCase):
    def test_population_sum_rule(self):
        s = np.array([[1, 0.3], [0.3, 1]])
        d, u = np.linalg.eigh(s)
        c = u.T / np.sqrt(d[:, None])
        v, cs = populations.project(c, s)
        np.testing.assert_allclose(v.T @ v, np.eye(2), atol=1e-14)
        np.testing.assert_allclose(c @ cs, np.eye(2), atol=1e-14)
        with self.assertRaises(ValueError):
            populations.project(c * 1.1, s)

    def test_bond_spectrum(self):
        st = SimpleNamespace(
            xyz=np.zeros((2, 3)),
            wf=SimpleNamespace(shells=[SimpleNamespace(center=i, l=0) for i in range(2)]),
            meta={"orbital_kind": "canonical"},
            basis=lambda k: None,
        )
        c = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        st.blocks = [(None, 1.0, 0, c, [2.0, 0.0], [-0.1, 0.1])]
        with patch.object(populations, "cross_overlap", return_value=np.eye(2)):
            row = populations.analyze(st, "1 2")
            self.assertEqual(row["hamiltonian"], "complete")
            self.assertAlmostEqual(row["ICOOP"], 0.0)
            self.assertAlmostEqual(row["ICOHP_eV"], -0.2 * populations.EV)
            self.assertAlmostEqual(row["electrons"], 2.0)
            st.blocks = [(None, 1.0, 0, c[:1], [2.0], [-0.1])]
            self.assertIn("projected", populations.analyze(st, "1 2")["hamiltonian"])

    def test_spatial_basins(self):
        rho = np.array([5, 2, 1, 2, 3, 4], float)[:, None, None]
        for periodic, n in [(False, 2), (True, 1)]:
            roots, labels = populations.basins(rho, np.eye(3), [periodic, False, False])
            self.assertEqual(len(roots), n)
            self.assertEqual(len(np.unique(labels)), n)

    def test_spin_current(self):
        values = np.zeros((4, 1, 1, 2), complex)
        values[0] = [1, 1j]
        values[1] = values[0] * 2j
        flux = populations.currents(values, [0.5], 0)[:, 0]
        np.testing.assert_allclose(flux, [1, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(
            populations.currents(values * np.exp(1j * 0.43), [0.5], 0)[:, 0], flux, atol=1e-14
        )

    def test_natural_selection_and_retention(self):
        dm = np.diag([1.98, 1.9, 0.1, 0.02])
        self.assertEqual(correlated.select(dm, [2, 3, 4, 5], 4, 0.04, 0.01, set())[:2], ([3, 4], 2))
        self.assertEqual(
            correlated.select(dm, [2, 3, 4, 5], 4, 0.04, 0.01, {2, 5})[:2], ([2, 3, 4, 5], 4)
        )
        with self.assertRaises(ValueError):
            correlated.select(dm, [2, 3, 4, 5], 4, 0.04, 0.05, set())

    def test_whole_water(self):
        self.assertEqual(collective.water_groups(["C", "O", "H", "H", "Na"], [1]), "0 2 3 4")
        with self.assertRaises(ValueError):
            collective.water_groups(["O", "H", "H"], [1])

    def test_bond_hysteresis(self):
        positions = [np.array([[0, 0, 0], [r, 0, 0.0]]) for r in [0.8, 2, 0.8, 2, 2, 1.2, 0.9, 0.9]]
        out = collective.reaction(
            positions, np.array([0.5, 0.5]), np.eye(3) * 10, [False] * 3, 1.1, 1.4, 2
        )
        self.assertEqual([x["frame"] for x in out["events"]], [3, 6])
        self.assertEqual(len(out["states"]), 2)

    def test_colvar_and_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "COLVAR").write_text("#! FIELDS time x y w\n0 1 1 1000\n1 2 2 999\n")
            self.assertEqual(collective.table(root)["series"]["x"], [1.0, 2.0])
            spec = root / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "protocol": "Free energy surface",
                        "values": {"path": "COLVAR", "bins": 2, "weight": 4},
                    }
                )
            )
            row = run(spec, root / "report", None, 0, 1)
            self.assertAlmostEqual(row["surface_kJ_mol"][1][1], 0.00831446261815324 * 300)
            self.assertIsNone(row["surface_kJ_mol"][0][1])
            self.assertTrue((root / "report/results.qvf").exists())

    def test_committee(self):
        pred = np.zeros((2, 2, 3))
        pred[0, 1, :2] = [0.3, 0.4]
        self.assertEqual(learning.committee([1, 1], pred, 0.4), (0.5, True))
        self.assertEqual(learning.committee([1, 1], pred, 0.6), (0.5, False))
        pred[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            learning.committee([1, 1], pred, 0.4)

    def test_acoustic_chain(self):
        fc = np.array([2 * np.eye(3), -np.eye(3), -np.eye(3)])
        cells = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
        f, _ = solid.frequencies(fc, cells, [1], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(f, 0)
        f, _ = solid.frequencies(fc, cells, [1], [0.5, 0.0, 0.0])
        self.assertTrue((f > 0).all())
        g, _ = solid.frequencies(fc, cells, [4], [0.5, 0.0, 0.0])
        np.testing.assert_allclose(f, 2 * g)

    def test_chern_gauge(self):
        k = 2 * np.pi * np.arange(12) / 12
        x, y = np.meshgrid(k, k, indexing="ij")
        z = -1 + np.cos(x) + np.cos(y)
        t = np.sin(x) - 1j * np.sin(y)
        h = np.array([[z, t], [t.conj(), -z]]).transpose(2, 3, 0, 1)
        v = np.linalg.eigh(h)[1][..., 0]

        def flux(c):
            links = []
            for axis in (0, 1):
                link = (c.conj() * np.roll(c, -1, axis=axis)).sum(axis=-1)
                links.append(link / abs(link))
            return solid.curvature(links)

        self.assertAlmostEqual(abs(flux(v).sum()) / (2 * np.pi), 1.0)
        np.testing.assert_allclose(flux(v), flux(v * np.exp(1j * (x + y))[..., None]), atol=1e-14)
        with self.assertRaises(ValueError):
            solid.link(np.zeros((1, 1)))

    def test_common_deck(self):
        args = (["H"], np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            comparison.orca_input(*args, "a\n%pal", 0, 2)
        self.assertIn("xyz 0 2", comparison.orca_input(*args, "def2-SVP", 0, 2))

    def test_standalone_worker(self):
        env = {
            "SLURM_PROCID": "0",
            "SLURM_STEP_ID": "batch.0",
            "SLURM_JOB_ID": "73",
            "OMP_NUM_THREADS": "2",
        }
        self.assertEqual(
            comparison.single_process(env), {"SLURM_JOB_ID": "73", "OMP_NUM_THREADS": "2"}
        )
        self.assertIn("SLURM_PROCID", env)

    def test_resources(self):
        self.assertEqual(advice.mesh(np.diag([5, 10, 5]), "XY", 0.4), [4, 2, 1])
        for cores in (1, 7, 32):
            a = advice.allocation(cores, 200, 4)
            self.assertLessEqual(a["ranks"] * a["threads"], cores)
