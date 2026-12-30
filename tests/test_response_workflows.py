"""Small independent invariants for the response, periodic and multistate workflows."""

import json
import unittest

import numpy as np

from vibe_cp2k import bloch_cas, bse_dynamics, convergence, embedding, mixing, socket_gradient


class Response(unittest.TestCase):
    def test_stationary_orbital_adjoint(self):
        e = np.array([[0.0, 2.0]])
        occ = np.array([[2.0, 0.0]])
        c = np.eye(2)[None]
        y = np.array([[[0.0, 0.0], [3.0, 0.0]]])
        z = socket_gradient.adjoint(e, c, occ, y, lambda x: 0.5 * x)
        np.testing.assert_allclose(z, [[[0, -0.5], [-0.5, 0]]])
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            socket_gradient.adjoint(e * 0, c, occ, y, lambda x: x)

    def test_canonical_metric(self):
        s = np.diag([2.0, 1.0])
        e, c, occ = socket_gradient.canonical(
            s, np.diag([-2.0, 1.0])[None], np.diag([1.0, 0.0])[None]
        )
        np.testing.assert_allclose(c[0].T @ s @ c[0], np.eye(2))
        np.testing.assert_allclose(occ, [[2, 0]])
        np.testing.assert_allclose(e, [[-1, 1]])

    def test_weights(self):
        record = {
            "root_energies": np.array([-2.0, -1.0]),
            "root_spin_square": np.zeros(2),
            "root_residuals": np.zeros(2),
            "root_weights": np.array([0.75, 0.25]),
            "averaged_roots": 2,
            "energy": -1.75,
            "spin_square": 0.0,
        }
        self.assertEqual(embedding.spectrum(record)["root_weights"], [0.75, 0.25])
        with self.assertRaises(ValueError):
            embedding.spectrum(record | {"energy": -1.5})

    def test_sector_and_gauge(self):
        rng = np.random.default_rng(42)
        phi = rng.normal(size=(3, 5, 5, 5)) + 1j * rng.normal(size=(3, 5, 5, 5))
        labels = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        cell = np.eye(3) * 4
        mesh = np.array([3, 1, 1])
        occ = np.array([1, 0, 0])
        h = np.diag([-1.0, 0.5, 1.0]).astype(complex)
        vals = []
        for phase in (np.ones(3), np.exp(1j * np.array([0.3, 0.4, 1.1]))):
            v = bloch_cas.bare_pairs(0.1 * phi * phase[:, None, None, None], labels / mesh, cell, 3)
            self.assertEqual(v[0, 1, 0, 1], 0)
            self.assertGreater(abs(v[0, 1, 0, 2]), 1.0e-8)
            np.testing.assert_allclose(v, v.transpose(1, 0, 3, 2).conj(), atol=1.0e-12)
            energy, d, dim = bloch_cas.exact(h, v, occ, labels, mesh)
            self.assertEqual(dim, 3)
            self.assertAlmostEqual(d.trace().real, 2)
            vals.append(energy)
        self.assertAlmostEqual(*vals)

    def test_restricted_transitions(self):
        from vibe_cp2k.post import summarize

        log = "BSE| 1 Singlet -TDA- 7.5\nBSE| 1 1 => 2 -TDA- 0.75\n"
        data = summarize("Excitons", "G0W0", log)
        self.assertEqual(data["printed_restricted_X_norm2"], [0.75**2])

    def test_signed_oscillator(self):
        log = "BSE| 1 Singlet -ABBA- 7.5\n"
        with self.assertRaises(ValueError):
            bse_dynamics.vectors(log)
        data = bse_dynamics.vectors(
            log + "BSE_VECTOR| -ABBA- => 1 1 3 4 1 -1.25\nBSE_VECTOR| -ABBA- <= 1 1 3 4 1 .75\n"
        )
        self.assertEqual(data["bse"].item(), -1.25)
        states = bse_dynamics.packets(np.ones((2, 1)), data["bse"], data["backward"])
        np.testing.assert_allclose(states["backward_norm"], 0.75**2)

    def test_transport(self):
        link = np.array([[[0, 1j], [-1, 0]]], complex)
        rows, _, _ = bse_dynamics.moving(np.zeros((2, 2, 2)), [1, 0], 0.1, link)
        np.testing.assert_allclose(rows[-1], [0, -1j])
        with self.assertRaises(ValueError):
            bse_dynamics.moving(np.zeros((2, 2, 2)), [1, 0], 0.1, 0 * link)

    def test_conservative_mixture(self):
        coords = np.array([[0.2, 0.0, 0.0], [1.7, 0.1, 0.0], [1.6, -0.1, 0.0]])
        cfg = {
            "mix_models": json.dumps(
                [
                    {"settings": {"component": 3}, "switch": ["1", "2 3", 1.0, 2.0]},
                    {"settings": {"component": 1}, "switch": [1, 3, 1.0, 2.0]},
                    {"settings": {"component": 2}},
                ]
            ),
            "smooth_distance": 0.15,
        }

        def point(x, s):
            k = s["component"]
            return k * np.sum(x * x) / 2, -k * x

        def energy(x):
            return mixing.mixed(x, 10 * np.eye(3), [True] * 3, cfg, {}, point)

        _, f, parts = energy(coords)
        self.assertAlmostEqual(sum(x["weight"] for x in parts), 1.0)
        for ij in np.ndindex(coords.shape):
            step = np.zeros_like(coords)
            step[ij] = 1.0e-6
            self.assertAlmostEqual(
                f[ij], (energy(coords - step)[0] - energy(coords + step)[0]) / 2.0e-6
            )

    def test_stress(self):
        cfg = {
            "strain": 0.00001,
            "cell_driver": "Anisotropic",
            "target_GPa": 0,
            "compressibility": 0.01,
            "cell_tau": 100,
        }
        a = np.array([[1.0, 0.5, 0], [0.5, -1.0, 0], [0, 0, 2.0]])
        change, p = mixing.pressure_step(
            lambda x: np.sum(x * a), np.eye(3) * 10, np.zeros_like(a), 0.2, cfg
        )
        np.testing.assert_allclose(p, -a * mixing.GPA / 1000)
        self.assertGreater(change[1, 1], 1.0)
        self.assertLess(change[0, 0], 1.0)

    def test_process_local_mpi(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from vibe_cp2k.learning import worker_env

        with TemporaryDirectory() as root:
            lib = Path(root) / "lib/mpich"
            lib.mkdir(parents=True)
            (lib / "libfabric.so.1").touch()
            with patch.dict(
                os.environ,
                {
                    "CP2K_ML_PYTHON": root + "/bin/python",
                    "LD_LIBRARY_PATH": "/cluster",
                    "CP2K_ML_PROVIDER": "",
                },
            ):
                self.assertEqual(worker_env("DeepMD")["LD_LIBRARY_PATH"], str(lib) + ":/cluster")
                self.assertIsNone(worker_env("NequIP"))
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/cluster")

    def test_joint_targets(self):
        rows = convergence.ladder({"electronic": "PM6"}, "NONE", 3)
        self.assertEqual(set(rows[0]), {"eps"})
        self.assertLess(rows[-1]["eps"], rows[0]["eps"])
        x = {"Energy": np.array(-5.0), "Forces": np.zeros((2, 3))}
        self.assertEqual(convergence.changes(x, x), {"Energy": 0.0, "Forces": 0.0})
        with self.assertRaises(ValueError):
            convergence.changes(x, x | {"Forces": np.zeros((1, 3))})
