"""Scientific input and output contracts, including unsupported combinations."""

import unittest

import numpy as np
from test_editor import water

from vibe_cp2k.generator import build
from vibe_cp2k.reports import bands, modes, stress_tensor
from vibe_cp2k.runtime import check_text


class ExtensionTests(unittest.TestCase):
    def test_sirius_path(self):
        from vibe_cp2k.pw_spectra import path_indices

        k, segments = path_indices("G 0 0 0\nX 0.5 0 0\nM 0.5 0.5 0", [4, 4, 4])
        np.testing.assert_array_equal(k, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 2, 0]])
        self.assertEqual(segments[-1]["start"], 2)
        with self.assertRaisesRegex(ValueError, "NGRIDK"):
            path_indices("G 0 0 0\nX 0.5 0 0", [3, 3, 3])

    def test_syntax(self):
        for opts, expected in [
            ({"admm": "On", "xc": "PBE0"}, "BASIS_SET AUX_FIT"),
            ({"correlation": "RI-MP2"}, "&RI_MP2"),
            ({"correlation": "RI-RPA"}, "&RI_RPA"),
            ({"correlation": "G0W0"}, "&GW"),
            ({"correlation": "G0W0", "bse": "Singlet", "bse_window": "20 10"}, "&BSE"),
            ({"correlation": "RI-MP2", "mp2_scale": "1.2 0.3"}, "SCALE_T 0.3"),
            ({"tddft": "On"}, "&TDDFPT"),
            ({"hubbard": "O 1 4.2"}, "U_MINUS_J [eV] 4.2"),
            ({"run": "MD", "metadyn": "Distance"}, "&METADYN"),
            ({"run": "BAND", "endpoint": "O 0 0 0\nH 0.75 0 0.6\nH -0.75 0 0.65"}, "&REPLICA"),
        ]:
            with self.subTest(settings=opts):
                inp = build(water(), opts)
                self.assertIn(expected, inp)
                self.assertIn("passed", check_text(inp))

    def test_preconditions(self):
        for opts in [
            {"hubbard": "Fe 2 4"},
            {"run": "BAND", "endpoint": "N 0 0 0"},
            {"run": "MD", "metadyn": "Distance", "distance_atoms": "1 9"},
            {"solvent": "Water"},
            {"band_path": "G 0 0 0\nX 0.5 0 0"},
        ]:
            with self.subTest(settings=opts), self.assertRaises(ValueError):
                build(water(), opts)

    def test_solvent(self):
        opts = {"solvent": "Water", "nwater": 5, "box": "14 14 14", "boundary": "XYZ"}
        text = build(water(), opts)
        self.assertEqual(text, build(water(), opts))
        rows = text.split("&COORD\n")[1].split("&END")[0].strip().splitlines()
        self.assertEqual(len(rows), 18)
        pts = np.array([row.split()[1:] for row in rows], float)
        for i in range(3, 18, 3):
            delta = pts[i : i + 3, None] - pts[:i]
            self.assertGreaterEqual(
                np.linalg.norm(delta - 14 * np.rint(delta / 14), axis=-1).min(), 1.7
            )

    def test_stress(self):
        log = "STRESS| Analytical stress tensor [bar]\nSTRESS| x y z\nSTRESS| x 1e4 0 0\nSTRESS| y 0 1e4 0\nSTRESS| z 0 0 1e4\n"
        np.testing.assert_allclose(stress_tensor(log) * 29421.015696, -np.eye(3), atol=1.0e-7)
        with self.assertRaises(ValueError):
            stress_tensor(log[:-12])

    def test_truncated(self):
        with self.assertRaises(ValueError):
            bands("# Set 1: 2 special points, 4 k-points, 6 bands")
        with self.assertRaises(ValueError):
            modes("NORMAL MODES - CARTESIAN DISPLACEMENTS\nVIB|Frequency (cm^-1) 23.0", ["H"])
