"""Small response, force-field, statistical and plane-wave regression cases."""

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vibe_cp2k import adaptive, coupling, many_body, model_store, plane_waves, response, sampling
from vibe_cp2k.embed_opt import relax
from vibe_cp2k.provenance import staged_text


class Advanced(unittest.TestCase):
    def test_scoped_include(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            inp = folder / "calculation.inp"
            inc = folder / "method.inc"
            inp.write_text("@INCLUDE method.inc\n")
            inc.write_text("METHOD SIRIUS\n")
            self.assertIn("METHOD SIRIUS", staged_text(inp, [inp, inc]))
            with self.assertRaises(ValueError):
                staged_text(inp, [inp])

    def test_fit(self):
        body = """&GLOBAL
 RUN_TYPE MTLR
&END GLOBAL
&FORCE_EVAL
 &MTLR
  &TARGET
   ATOM 2
  &END TARGET
 &END MTLR
 &COORD
  H 0 0 0
  O 0 0 1
 &END COORD
 &KIND O
  &DFT_PLUS_U
   L 1
   U_MINUS_J [eV] 0.1
  &END DFT_PLUS_U
 &END KIND
&END FORCE_EVAL
"""
        log = """ MTLR| Target KIND index: 2
 MTLR| Target atom index: 2
 MTLR| U/J iteration 1 results for KIND 2.
 MTLR| Parameter Old New Change
 MTLR| Hubbard U 0.1 2.5 2.4
 MTLR| Hund J 0 0.3 0.3
 MTLR| U and J converged after 1 iterations.
 MTLR| Final parameters for KIND 2:
 MTLR| Calculated Hubbard U: 2.5 eV
 MTLR| Calculated Hund J: 0.3 eV
 MTLR| Recommended CP2K input parameters:
 MTLR| U_MINUS_J [eV] 2.2
 MTLR| J [eV] 0.3
PROGRAM ENDED AT
"""
        deck = response.fitted_input(body, log)
        self.assertIn("RUN_TYPE ENERGY", deck)
        self.assertNotIn("&MTLR", deck)
        self.assertIn("U_MINUS_J [eV] 2.2", deck)
        np.testing.assert_allclose(
            response.plot(response.minimum_tracking(log), "MTLR U − J")[1], [2.2]
        )
        for bad in (log.replace("converged after", "did not converge"), log.replace("2.2", "2.1")):
            with self.assertRaises(ValueError):
                response.fitted_input(body, bad)

    def test_registration(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, VIBE_CP2K_MODELS=str(Path(folder) / "library")),
        ):
            p = Path(folder) / "model.pth"
            with zipfile.ZipFile(p, "w") as archive:
                archive.writestr("a/extra/type_names", "H O")
                archive.writestr("a/code/__torch__/nequip/a.py", "")
                archive.writestr("a/code/__torch__/allegro/b.py", "")
            record = model_store.register("water", p)
            self.assertEqual(record["method"], "Allegro")
            with self.assertRaises(FileExistsError):
                model_store.register("water", p)
            with self.assertRaises(ValueError):
                model_store.resolve("@water", "NequIP")
            path = model_store.stage("water", folder)
            self.assertEqual(path.read_bytes(), p.read_bytes())
            text = f"POT_FILE_NAME {path.name}"
            path.unlink()
            model_store.prepare(text, folder)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                model_store.prepare(text, folder)
            with self.assertRaises(ValueError):
                model_store.entry("../x")

    def test_whole_groups(self):
        o = SimpleNamespace(qm_groups="-1 2-3", qm_charge=1, qm_enter=1.5, qm_leave=2.0)
        xyz = np.array([[0, 0, 0], [9, 0, 0], [5, 0, 0], [6, 0, 0]], float)
        a, q, groups = adaptive.select(o, xyz, 10 * np.eye(3), "XYZ", [1])
        self.assertEqual((a, q), ([1, 2, 3], 0))
        xyz[1, 0] = 8.25
        self.assertEqual(adaptive.select(o, xyz, 10 * np.eye(3), "XYZ", [1], groups)[0], a)
        self.assertEqual(adaptive.select(o, xyz, 10 * np.eye(3), "XYZ", [1])[0], [1])

    def test_sites(self):
        p = {"O": (0, 0, -0.8)}
        o = SimpleNamespace(polar_shells="O -1 0.1 20", virtual_sites="2 1 3 .3 .2 -.2")
        sections = adaptive.particles(
            o, p, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.eye(3), "NONE"
        )
        self.assertIn("CORE_CHARGE 0.2", sections[0])
        np.testing.assert_allclose(o.sites[0][1], [0.3, 0.2, 0])

    def test_statistics(self):
        kt = sampling.KB * 300
        windows = [
            {"center": [-1], "K": [kt * 0.25], "samples": [-1, -1, 1]},
            {"center": [1], "K": [kt * 0.25], "samples": [1, 1, -1]},
        ]
        for method in ("MBAR", "WHAM"):
            result = sampling.umbrella(windows, [[-2, 2, 2]], 300, method)
            np.testing.assert_allclose(result["probability"], [0.5, 0.5])
            np.testing.assert_allclose(np.sum(result["overlap"], axis=1), 1)
            single = sampling.umbrella(
                [{"center": [0], "K": [kt], "samples": [0, 1]}], [[-0.5, 1.5, 2]], 300, method
            )
            np.testing.assert_allclose(single["free_energy_Ha"], [kt, 0], atol=1.0e-14)
        with self.assertRaises(ValueError):
            sampling.umbrella(windows, [[0, 2, 4]], 300)

    def test_restart_bias(self):
        body = """ &METAVAR
 &END METAVAR
 &METAVAR
 &END METAVAR
 WELL_TEMPERED T
 WTGAMMA 5
 NHILLS_START_VAL 1
 &SPAWNED_HILLS_POS
  0 6
 &END SPAWNED_HILLS_POS
 &SPAWNED_HILLS_SCALE
  1 1
 &END SPAWNED_HILLS_SCALE
 &SPAWNED_HILLS_HEIGHT
  2
 &END SPAWNED_HILLS_HEIGHT
 """
        r = sampling.deposited(body, [[-0.5, 0.5, 1], [-0.5, 0.5, 1]], [0, 6])
        self.assertAlmostEqual(r["bias_Ha"][0][0], 1.6)
        with self.assertRaises(ValueError):
            sampling.deposited(body.replace("1 1", "1 0"), [[-1, 1, 2], [-1, 1, 2]])

    def test_plane_wave(self):
        a = np.diag([2.0, 2.0, 2.0])
        psi = plane_waves.transform(
            np.array([[0, 0, 0], [1, 0, 0]]),
            np.array([[1.0, 1j]]) / np.sqrt(2),
            [0.25, 0, 0],
            a,
            17,
        )[0]
        self.assertAlmostEqual(float(np.mean(abs(psi[:-1, :-1, :-1]) ** 2) * 8), 1.0)
        np.testing.assert_allclose(psi[-1], 1j * psi[0])
        self.assertAlmostEqual(abs(psi[4, 0, 0]), 0.0)

    def test_many_body(self):
        data = {
            "gw_gap_eV": 4,
            "bse_states": [{"state": 1, "energy_eV": 3}],
            "bse_diagonalization": "ABBA",
        }
        many_body.enrich(data, "BSE| 1 3 => 4 -ABBA- 0.9\nBSE| 1 3 <= 4 -ABBA- 0.2\n")
        self.assertAlmostEqual(data["bse_states"][0]["printed_norm_difference"], 0.77)
        self.assertEqual(many_body.plot(data, "BSE gap offsets")[1], [1])
        self.assertAlmostEqual(
            many_body.diagnostics([2, 1, 1], False)["effective_unpaired_electrons"], 2
        )
        self.assertNotIn("effective_unpaired_electrons", many_body.diagnostics([1, 1], True))

    def test_bath(self):
        text = "RUN_TYPE MIMIC\n# VIBE_CP2K GROMACS 4 0.1"
        self.assertEqual(coupling.settings(text), (4, 0.1))
        self.assertEqual(coupling.settings(text + " 300 2 7"), (4, 0.1, 300, 2, 7))
        for bad in [" nan 2 45", " 1 -2 4", " 0 1 4", " 300 4 0", " 300 1"]:
            with self.assertRaises(ValueError):
                coupling.settings(text + bad)

    def test_optimizer(self):
        path = list(
            relax(lambda x: np.sum(x**2), [[0.5, 0, 0], [1.0, 0, 0]], [0], 0.001, 0.25, 1.0e-8, 5)
        )
        self.assertEqual(len(path), 3)
        self.assertAlmostEqual(path[-1][1], 1)
        self.assertTrue(np.all(path[-1][0][1] == [1, 0, 0]))
