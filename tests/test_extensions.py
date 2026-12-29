"""Numerical invariants of the 1.2 workflows."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vibe_cp2k import ao_matrices, comparison, partition, populations, wannier


class Analysis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fractional_partition(self):
        rho = np.array([5, 2, 1, 3, 4], float)[:, None, None]
        step = np.diag([0.3, 1, 1])
        for periodic in [False, True]:
            axes = [periodic, False, False]
            maxima, _ = populations.basins(rho, step, axes)
            total = partition.fractional(rho, step, axes, maxima)
            np.testing.assert_allclose(total, [15] if periodic else [7 + 1 / 3, 7 + 2 / 3])

    def test_direct_matrix_and_incomplete_window(self):
        c = np.array([[1.0, 1.0]]) / np.sqrt(2)
        st = SimpleNamespace(
            xyz=np.zeros((2, 3)),
            meta={"orbital_kind": "canonical"},
            wf=SimpleNamespace(shells=[SimpleNamespace(center=i, l=0) for i in range(2)]),
            basis=lambda k: None,
            blocks=[(None, 1.0, 0, c, [2.0], [-0.1])],
        )
        p = self.root / "ao.dat"
        p.write_text(
            "OVERLAP MATRIX\n 1 2\n1 1 H 1s 1 0\n2 2 H 1s 0 1\n KOHN-SHAM MATRIX\n 1 2\n1 1 H 1s 0 -.1\n2 2 H 1s -.1 0\n"
        )
        with patch("vibe_cp2k.overlap.cross_overlap", return_value=np.eye(2)):
            m = ao_matrices.operators(p, st)
            out = populations.analyze(st, "1 2", matrices=m)
            self.assertAlmostEqual(out["ICOHP_eV"], -0.2 * populations.EV)
            p.write_text(p.read_text().replace("-.1", "-.2"))
            with self.assertRaisesRegex(ValueError, "eigenvalue"):
                ao_matrices.operators(p, st)

    def test_wannier_chain(self):
        p = self.root / "hr.dat"
        p.write_text("chain\n1\n3\n1 1 1\n-1 0 0 1 1 -1 0\n0 0 0 1 1 3 0\n1 0 0 1 1 -1 0\n")
        k = wannier.path_points("0 0 0\n0.5 0 0", 2)
        np.testing.assert_allclose(wannier.interpolate(p, k, 1).ravel(), [1, 3, 5])

    def test_comparison(self):
        for method in comparison.FUNCTIONALS:
            text = comparison.orca_input(
                ["O", "H"], [[0, 0, 0], [0, 0, 0.97]], "def2-SVP", 0, 2, method
            )
            self.assertIn(f"! {method} ", text)
            self.assertIn("* xyz 0 2", text)
        self.assertEqual(comparison.cp_basis("def2-SVP", "Match"), "Ahlrichs-def2-SVP")
        self.assertEqual(comparison.cp_basis("def2-SVP", "6-31G*"), "6-31G*")
        with self.assertRaises(ValueError):
            comparison.orca_input([], [], "bad\nline", 0, 2)

    def test_spinor_metric_and_current(self):
        from vibe_cp2k import ao_matrices

        st = SimpleNamespace(
            xyz=np.zeros((1, 3)),
            meta={"orbital_kind": "canonical"},
            wf=SimpleNamespace(shells=[SimpleNamespace(center=0, l=0)]),
            basis=lambda k: None,
            blocks=[(None, 1.0, 0, np.eye(2).reshape(2, 2, 1), [1.0, 0.0], [-1.0, 1.0])],
        )
        path = self.root / "soc.npz"
        velocity = np.array([[[[0, 1], [1, 0]], np.zeros((2, 2)), np.zeros((2, 2))]])
        np.savez(path, S=np.ones((1, 1, 1)), H=[np.diag([-1.0, 1.0])], velocity=velocity)
        with patch("vibe_cp2k.overlap.cross_overlap", return_value=np.eye(1)):
            mat = ao_matrices.operators(path, st, True)
            self.assertAlmostEqual(populations.analyze(st, matrices=mat)["electrons"], 1.0)
            self.assertEqual(mat[0][2][0, 0, 1], 1.0)
        data = np.zeros((4, 1, 1, 2), complex)
        data[0, 0, 0, 0] = 1
        data[1, 0, 0, 1] = 1j
        flux = populations.currents(data, [1.0], 0)
        self.assertAlmostEqual(flux[4, 0], 0.5)
        self.assertAlmostEqual(flux[1, 0], 0.0)

    def test_learning_gate(self):
        from vibe_cp2k.learning_md import acceptable

        limits = {"max_e": 0.1, "max_f": 0.2}
        report = {"count": 4, "errors": [[0.05, 0.2], [0.02, 0.1]]}
        self.assertTrue(acceptable(report, limits))
        for value in [np.nan, 0.21]:
            report["errors"][0][1] = value
            self.assertFalse(acceptable(report, limits))

    def test_exchange_groups_and_restart(self):
        from vibe_cp2k.coupled import partitions
        from vibe_cp2k.exchange import components, prepare

        self.assertEqual(
            components(6, [(0, 1), (2, 3), (4, 5)], [0, 0, 0.4, 0.6, 0, 0], [1], [6]), "1 3 4"
        )
        with self.assertRaises(ValueError):
            components(1, [], [0.5], [], [])
        cfg = {
            "qm_atoms": "1",
            "fixed_mm": "3",
            "water": "Manual groups",
            "qm_groups": "-1 2",
            "alignment": "Initial geometry",
            "offsets": "",
        }
        args = [cfg, {}, ["H"] * 3, np.zeros((3, 3)), np.eye(3), "NONE", 0, self.root]
        result = prepare(*args, lambda x, o: (o["qm_charge"] * 10.0, None), False)
        self.assertEqual(result["offsets_Ha"], [-10.0])
        self.assertEqual(prepare(*args, None, True), result)
        x = np.zeros((9, 3))
        x[1:8, 0] = 1.5
        choices = list(
            partitions(
                x, np.eye(3), [False] * 3, [1], "\n".join(f"0 {i}" for i in range(2, 9)), 1, 2, 0
            )
        )
        self.assertEqual(len(choices), 128)
        self.assertAlmostEqual(sum(c[2] for c in choices), 1.0)
        np.testing.assert_allclose(sum(c[3] for c in choices), 0, atol=1.0e-12)

    def test_active_density_checks(self):
        from vibe_cp2k.orbital_relaxation import verify

        h = np.array([[-1.0]])
        v = np.ones((1, 1, 1, 1))
        verify(np.array([[2.0]]), 2 * v, (1, 1), h, v, -1.0)
        with self.assertRaises(ValueError):
            verify(np.array([[2.0]]), v, (1, 1), h, v, -1.0)

    def test_unfold(self):
        from vibe_cp2k.elph import unfold

        phases = np.exp(1j * np.array([0.213, 1.04]))
        c = np.array([[1.0, 1.0], [1.0, -1.0]]) * phases[:, None] / np.sqrt(2)
        u, e, err = unfold(
            c, np.array([-1, 1]), np.array([[0], [1]]), np.array([[0, 0, 0], [1, 0, 0]]), [2, 1, 1]
        )
        np.testing.assert_allclose(e.ravel(), [-1.0, 1.0])
        self.assertLess(err, 1e-10)
        np.testing.assert_allclose(abs(u[:, :, 0]), np.eye(2), atol=1.0e-12)
        with self.assertRaises(ValueError):
            unfold(
                c[:1],
                np.array([-1]),
                np.array([[0], [1]]),
                np.array([[0, 0, 0], [1, 0, 0]]),
                [2, 1, 1],
            )

    def test_wilson_winding(self):
        from vibe_cp2k.wilson import parity, spectrum

        rng = np.random.default_rng(99)
        for mass, expected in [(-1.0, 1), (-3.0, 0)]:
            centres = []
            for ky in np.linspace(0, np.pi, 25):
                states = []
                for kx in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                    z = mass + np.cos(kx) + np.cos(ky)
                    p = np.sin(kx) - 1j * np.sin(ky)
                    h = np.array([[z, p], [p.conjugate(), -z]])
                    v = np.linalg.eigh(h)[1][:, 0]
                    w = np.linalg.eigh(np.array([[z, -p.conjugate()], [-p, -z]]))[1][:, 0]
                    gauge = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
                    states.append(np.stack([np.r_[v, 0, 0], np.r_[0, 0, w]], axis=1) @ gauge)
                centres.append(
                    spectrum(
                        [
                            a.conj().T @ b
                            for a, b in zip(states, states[1:] + states[:1], strict=True)
                        ]
                    )
                )
            self.assertEqual(parity(centres)[0], expected)
        with self.assertRaises(ValueError):
            parity([[0, 0.3], [0, 0.2], [0, 0]])
