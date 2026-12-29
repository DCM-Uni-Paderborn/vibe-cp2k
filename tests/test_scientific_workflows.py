"""Small analytic fixtures for electronic fields, coupled dynamics and statistical workflows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vibe_cp2k import sampling
from vibe_cp2k.batch import inputs
from vibe_cp2k.coupled import partitions, project
from vibe_cp2k.electronic import details
from vibe_cp2k.excitations import excited
from vibe_cp2k.experiments import FORMS, run
from vibe_cp2k.optics import collect
from vibe_cp2k.plane_waves import derivatives, symmetry
from vibe_cp2k.tracking import PlaneBasis, assign


class Physics(unittest.TestCase):
    def test_uniform_current(self):
        class Reader:
            def read_binary_member(self, _sid, key):
                return {
                    "occupations": np.array([[2.0]]),
                    "g_0": np.array([[1, 0, 0]]),
                    "c_0": np.array([[[[1.0, 0.0]]]]),
                }[key]

        meta = {
            "kpoints": [[0.25, 0, 0]],
            "weights": [1],
            "components": 1,
            "bands": 1,
            "gamma_reduced": False,
        }
        for key, expected in [("elf", 1.0), ("laplacian", 0.0)]:
            req = SimpleNamespace(field=key, grid=6, convention="becke")
            grid = derivatives(Reader(), "pw", meta, np.eye(3) * 4, req)
            np.testing.assert_allclose(grid, expected, atol=1.0e-11)

    def test_matching_miller_indices_and_phase(self):
        g = np.array([[0, 0, 0], [1, 0, 0]])
        p = PlaneBasis(np.zeros(3), g, 1)
        q = PlaneBasis(p.k, g[::-1], 1)
        overlap = p.overlap(q, np.eye(2), np.eye(2))
        a = assign(overlap, [1, 2], [1, 0], 1e-5)
        np.testing.assert_allclose(abs(a.transform), np.eye(2)[::-1])
        op = SimpleNamespace(
            k=lambda point, rev: -point if rev else point, translation=np.array([0.5, 0, 0])
        )
        gt, c, k = symmetry(g, np.array([[1j, 1]]), [0.5, 0, 0], op, True)
        np.testing.assert_array_equal(gt, -g)
        np.testing.assert_allclose(c, [[1, -1j]], atol=1.0e-12)
        self.assertEqual(k[0], -0.5)

    def test_switch_derivative(self):
        x = np.array([[0.0, 0.0, 0.0], [1.5, 0, 0], [5, 0, 0]])

        def state(x):
            parts = list(partitions(x, np.eye(3) * 10, [True] * 3, [1], "0 2", 1, 2, 0))
            self.assertAlmostEqual(sum(t[2] for t in parts), 1.0)
            np.testing.assert_allclose(sum(t[3] for t in parts), 0.0, atol=1.0e-12)
            return parts[0]

        delta = np.zeros_like(x)
        delta[1, 0] = 1.0e-6
        np.testing.assert_allclose(
            (state(x + delta)[2] - state(x - delta)[2]) / 2.0e-6, state(x)[3][1, 0]
        )

    def test_constraints(self):
        x = np.array([[0.2, 0, 0], [3.3, 0, 0]])
        v = np.array([[0.1, 0.2, 0], [-0.5, 0, 0]])
        mass = np.array([1.0, 2.0])
        prior = mass @ v
        project(x, v, mass, [(0, 1, 1.0)], np.eye(3) * 4, [True] * 3)
        self.assertAlmostEqual(x[0, 0] - x[1, 0] + 4.0, 1.0)
        self.assertAlmostEqual(v[0, 0], v[1, 0])
        np.testing.assert_allclose(prior, mass @ v)


class Analysis(unittest.TestCase):
    def test_periodic_surface(self):
        surface = {"free_energy_Ha": [0, None, 1, 2], "axes_au": [[0, 1, 2, 3]]}
        with self.assertRaises(ValueError):
            sampling.barrier(surface, [[0], [2]])
        self.assertEqual(sampling.barrier(surface, [[0], [2]], [4])["barrier_Ha"], 2.0)

    def test_block_statistics(self):
        config = {
            "windows": [{"center": [0], "K": [0], "samples": [0.0, 1.0] * 15}],
            "grid": [[-0.5, 1.5, 2]],
            "temperature": 300,
        }
        res = sampling.umbrella(**config)
        errors = sampling.uncertainties(config, res, samples=6, block=2)
        np.testing.assert_allclose(errors["uncertainty_Ha"], 0.0, atol=1e-12)

    def test_optical_rows(self):
        log = """ BSE| 1 UKS -TDA- 2.5
 BSE| 1 β 4 => 7 -TDA- 0.81
 BSE| 1 -TDA- 0.1 0.2 0.3 0.04
 BSE| 1 -TDA- 1 0.91
 BSE|
"""
        state = excited(log)["bse_states"][0]
        self.assertEqual(state["printed_components"][0]["spin"], "beta")
        self.assertEqual(state["nto_weights"][0]["weight"], 0.91)
        self.assertEqual(state["oscillator_strength"], 0.04)
        self.assertFalse(details("CDFT", "CDFT SCF loop FAILED to converge")["converged"])

    def test_response(self):
        data = collect("Raman", " VIB|Frequency (cm^-1)  100 200\n VIB|Raman (A^4/amu)  2 3")
        self.assertEqual(data["activity_A4_amu"], [2, 3])
        data = collect(
            "Nonlinear optics",
            "NONLINEAR_OPTICS| ω_out = 2 eV\n NONLINEAR_OPTICS| 3D XYZ 0.12 -2e-6",
        )
        self.assertEqual(data["XYZ_imag"], [-2.0e-6])

    def test_forms_and_series(self):
        for name, rows in FORMS.items():
            self.assertEqual(len(rows), len({row[0] for row in rows}), name)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "initial.xyz").write_text("1\nAtom\nH 0 0 0\n")
            config = {"xyz": "initial.xyz", "grid": {"cutoff": [120, 140], "eps": [1.0e-7, 1.0e-8]}}
            self.assertEqual(len(list(inputs(config, d))), 4)
            (d / "samples").write_text("1\n2\n3\n4\n")
            p = d / "spec.json"
            p.write_text(
                json.dumps(
                    {
                        "protocol": "Statistical uncertainty",
                        "values": {"file": "samples", "block": 1, "samples": 10},
                    }
                )
            )
            result = run(p, d / "results", None, 0, 1)
            self.assertEqual(result["mean"], 2.5)
            self.assertTrue((d / "results/results.json").is_file())
