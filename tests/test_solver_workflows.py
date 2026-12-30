"""Small analytic checks for the solver, force and wavepacket interfaces."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vibe_cp2k import active, advice, coupled, embedding, wavepacket
from vibe_cp2k.generator import options
from vibe_cp2k.runtime import Plan


class SolverWorkflows(unittest.TestCase):
    def deck(self, solver, **kw):
        cfg = options(
            {
                "active": solver,
                "run": "ENERGY",
                "electronic": "GAPW",
                "as_electrons": 2,
                "as_indices": "1 2",
                **kw,
            }
        )
        with patch("vibe_cp2k.schema.catalog", return_value={"paths": {}}):
            return active.block(cfg, 2, "NONE", 1, 2)

    def test_solver_arguments(self):
        for solver, values, flags in [
            ("Qiskit SQD", {"sqd_complete": "4"}, ["--spin-complete", "4", "--shots"]),
            ("PyBEST", {"pair_method": "oo-pccd"}, ["--method", "oo-pccd"]),
            (
                "vibe-qc FCI",
                {"as_roots": 2, "as_average": "On", "as_transitions": "On"},
                ["--state-avg", "--nroots", "2", "--backend", "vibe"],
            ),
        ]:
            cmd = active.worker_command(solver, self.deck(solver, **values))
            self.assertTrue(set(flags).issubset(cmd))
        with self.assertRaises(ValueError):
            self.deck("PySCF FCI", as_transitions="On")
        self.deck("PySCF FCI", as_selection="AVAS", as_atoms="1 2", as_shells="1s")

    def test_dmrg(self):
        text = '# vibe-cp2k dmrg = {"threads":2,"schedule":[[8,4],[32,5]]}'
        cmd = active.worker_command("block2 DMRG", text)
        self.assertIn("staged_dmrg.py", str(cmd[2]))
        self.assertEqual(cmd[cmd.index("--threads") + 1], "2")
        self.assertEqual(active.schedule("8 4\n32 5", 64), [[8, 4], [32, 5]])
        for schedule in ("16 4\n8 5", "32 3", "128 6"):
            with self.assertRaises(ValueError):
                active.schedule(schedule, 64)

    def test_average(self):
        state = {
            "root_energies": np.array([-2.0, -1.0]),
            "root_spin_square": np.zeros(2),
            "root_residuals": np.zeros(2),
            "averaged_roots": 2,
            "energy": -1.5,
            "spin_square": 0.0,
        }
        self.assertAlmostEqual(embedding.spectrum(state)["root_gaps_eV"][1], 27.211386245981)
        with self.assertRaises(ValueError):
            embedding.spectrum(state | {"energy": -2.0})

    def test_density(self):
        c = np.array([[0.6, 0.8j, 0], [0, 0, 1]])
        d = np.array([np.diag(v) for v in np.eye(3)])[:, None]
        t = np.zeros((3, 1, 3, 3))
        for k, (i, j) in enumerate(zip(*np.triu_indices(3, 1), strict=True)):
            t[k, 0, j, i] = 1
        actual = wavepacket.active_density(c, d, t)
        np.testing.assert_allclose(actual[:, 0], np.einsum("ti,tj->tij", c, c.conj()))
        with self.assertRaises(ValueError):
            wavepacket.active_density(c, d, t[:2])

    def test_rabi(self):
        h = np.tile([[0, 1], [1, 0]], (2, 1, 1))
        c = wavepacket.propagate(h, [1, 0], wavepacket.HBAR * np.pi / 4)
        np.testing.assert_allclose(abs(c) ** 2, [[1, 0], [0.5, 0.5], [0, 1]], atol=1.0e-12)
        basis = np.array([np.diag(row) for row in np.eye(2)])
        x = wavepacket.excitons(c, basis)
        np.testing.assert_allclose(x["weights"][1], [0.5, 0.5])
        np.testing.assert_allclose(x["electron_population"], abs(c) ** 2)
        h[1, 1, 0] = 0
        with self.assertRaises(ValueError):
            wavepacket.propagate(h, [1, 0], 0.1)
        with self.assertRaises(ValueError):
            wavepacket.excitons(c, 2 * basis)

    def test_landauer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cp2k.trans"
            path.write_text("# Energy (a.u.) Transmission function\n-1 1\n1 1\n")
            self.assertAlmostEqual(wavepacket.transmission(path)[1, 0], 27.211386245981)
        tab = [[-3, 1, 0.25, 0.75], [3, 1, 0.25, 0.75]]
        r = wavepacket.transport(tab, [-0.5, 0, 0.5], 0.1, 100)
        np.testing.assert_allclose(r["conductance_S"], wavepacket.G0, rtol=1.0e-9)
        np.testing.assert_allclose(r["current_A"], wavepacket.G0 * np.array([-0.5, 0, 0.5]))
        np.testing.assert_allclose(np.sum(r["spin_current_A"], axis=1), r["current_A"])
        with self.assertRaises(ValueError):
            wavepacket.transport(tab, [6], 0, 300)

    def test_pruning(self):
        def terms(x):
            coords = np.zeros((4, 3))
            coords[:, 0] = [0, x, 2.1, 4]
            return list(
                coupled.partitions(
                    coords, np.eye(3) * 10, [False] * 3, [1], "0 2\n0 3", 1, 3, 0, 0.12
                )
            )

        middle = terms(2.2)
        self.assertAlmostEqual(sum(t[2] for t in middle), 1.0)
        np.testing.assert_allclose(sum(t[3] for t in middle), 0, atol=1.0e-12)
        for row, a, b in zip(middle, terms(2.200001), terms(2.199999), strict=True):
            self.assertAlmostEqual(row[3][1, 0], (a[2] - b[2]) / 2.0e-6, places=7)
        self.assertLess(len(terms(2.8)), 4)

    def test_subtractive(self):
        def evaluate(r, sym, label):
            k = 3 if label == "high" else 1
            return 0.5 * k * (r * r).sum(), -k * r

        x = np.eye(3)
        energy, f = coupled.subtractive(x, "HHH", [3, 1], evaluate)
        self.assertEqual(energy, 3.5)
        np.testing.assert_allclose(f, -np.diag([3.0, 1.0, 3.0]))

    def test_triclinic_box(self):
        cell = np.array([[10, 0, 0], [2, 11, 0], [-1, 4, 12]])
        np.testing.assert_allclose(coupled.gro_box(cell), [1, 1.1, 1.2, 0, 0, 0.2, 0, -0.1, 0.4])
        with self.assertRaises(ValueError):
            coupled.gro_box(cell.T)

    def test_unconverged(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(advice, "run", return_value={"settings": {"electronic": "GPW"}}),
            patch("vibe_cp2k.automation.convergence", return_value={"converged": False}),
        ):
            root = Path(tmp)
            cfg = {"observable": "Energy", "budget": 3, "periodic": "NONE", "tolerance": 1.0e-5}
            result = advice.automatic(None, cfg, {}, root, Plan(1, 1), 0, 1)
            self.assertFalse(result["converged"])
            self.assertFalse((root / "recommended.inp").exists())
            self.assertIn("exhausted", json.loads((root / "diagnosis.json").read_text())["action"])
        self.assertIn("MAX_SCF", advice.diagnose("SCF run NOT converged"))

    @unittest.skipUnless(find_spec("ase"), "Install ASE for radial fits")
    def test_pair_derivative(self):
        from ase import Atoms

        from vibe_cp2k.ml_backend import features

        a = Atoms(
            "HHeH", positions=[[0, 0, 0], [0.7, 0, 0], [0, 1.0, 0]], cell=[4.0, 6.0, 6.0], pbc=True
        )
        model = {"centers": [0.5, 1.5], "width": 0.5, "cutoff": 5.0, "species": [1, 2]}
        f = features(a, model)
        a.positions[1, 0] += 0.000001
        plus = features(a, model)[0]
        a.positions[1, 0] -= 0.000002
        minus = features(a, model)[0]
        np.testing.assert_allclose(f[4], (minus - plus) / 2.0e-6, atol=1.0e-9)
