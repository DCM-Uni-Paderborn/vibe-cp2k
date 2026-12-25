"""Portable CP2K output is independent of the experimental QVF build."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from water_case import water

from vibe_cp2k.bloch import Rows
from vibe_cp2k.generator import build
from vibe_cp2k.spinor import read_mokp_spinors
from vibe_cp2k.trajectory import _xyz_frames
from vibe_cp2k.wavefunction import _kpoint_count


class Portable(unittest.TestCase):
    def test_gapw_grid(self):
        st = water()
        opts = {"properties": "Density", "gapw_grid": "TOTAL_DENSITY"}
        self.assertIn("DENSITY_INCLUDE TOTAL_DENSITY", build(st, opts | {"electronic": "GAPW"}))
        self.assertNotIn("DENSITY_INCLUDE", build(st, opts | {"electronic": "GPW"}))

    def test_partial_images_and_derivatives(self):
        from types import SimpleNamespace

        from vibe_cp2k.partial import _basis

        shell = SimpleNamespace(pure=True, l=2, center=0, coefficients=[1.0], exponents=[0.6])
        wf = SimpleNamespace(n_ao=5, shells=[shell])

        def basis(x):
            return _basis(x, wf, np.zeros((1, 3)), np.eye(3) * 5, (True, True, False), True)

        x = np.array([[0.56, -0.23, 0.84]])
        result = basis(x)
        np.testing.assert_allclose(basis(x + [5, -5, 0]), result, atol=1e-13)
        self.assertFalse(np.allclose(basis(x + [0, 0, 5]), result))
        lap = 0
        h = 1e-4
        for axis, v in enumerate(np.eye(3) * h):
            lo, hi = basis(x - v)[0], basis(x + v)[0]
            np.testing.assert_allclose((hi - lo) / (2 * h), result[axis + 1], atol=1e-7)
            lap += (hi + lo - 2 * result[0]) / h**2
        np.testing.assert_allclose(lap, result[4], atol=1e-6)

    def test_openmp_linkage(self):
        from vibe_cp2k.diagnostics import openmp_libraries

        lines = ["dyld[1]: /lib/libomp.dylib", "dyld[1]: /lib/libgomp.1.dylib", "libfoo.dylib"]
        self.assertEqual(openmp_libraries(lines * 2), ["gomp", "omp"])

    def test_brillouin_headers(self):
        table = " BRILLOUIN| List of Kpoints [2 Pi/Bohr]       2\n BRILLOUIN| Number    Weight"
        count = " BRILLOUIN| Number of k-points             2"
        for log in (table, count, table + "\n" + count):
            self.assertEqual(_kpoint_count(log), 2)
        for log in (
            " BRILLOUIN| Number   Weight",
            table + "\n" + count[:-1] + "3",
            count[:-1] + "0",
        ):
            with self.assertRaisesRegex(ValueError, "k-point count"):
                _kpoint_count(log)

    def test_saved_settings(self):
        for writer in ("Portable", "Portable + density matrix", "Native QVF + density matrix"):
            inp = build(water(), {"wf_writer": writer})
            self.assertIn("&MO_MOLDEN ON", inp)
            self.assertNotIn("&QVF", inp)
            self.assertEqual("VIBE_CP2K DENSITY_MATRIX" in inp, writer.endswith("matrix"))

    def test_older_molden_export(self):
        with patch(
            "vibe_cp2k.schema.catalog",
            return_value={"paths": {"FORCE_EVAL/DFT/PRINT/MO_MOLDEN/GTO_KIND": 0}},
        ):
            text = build(water(), {"wavefunction": "Occupied + 3 virtual"})
            self.assertIn("ADDED_MOS 3", text)
            self.assertIn("GTO_KIND SPHERICAL", text)
            for key in ("UNIT BOHR", "NLUMO", "WRITE_PSEUDO", "WRITE_CELL", "MARK_GHOST"):
                self.assertNotIn(key, text)
            with self.assertRaisesRegex(ValueError, "diagonalization"):
                build(water(), {"wavefunction": "Occupied + 3 virtual", "scf": "OT"})

    def test_inline_spinors(self):
        block = """# BEGIN_SPINORS ikp = 1
# SPINOR_EIGENVALUES
-0.8 -0.5
# SPINOR_OCCUPATIONS
1 0
# SPINOR_COEFFICIENTS
0 1 0 0
0 0 1 0
# END_SPINORS ikp = 1
"""
        mix, e, f = read_mokp_spinors(Rows(io.StringIO(block)), 0, 1)
        np.testing.assert_array_equal(mix[:, :, 0], [[1j, 0], [0, 1]])
        self.assertEqual(e, [-0.8, -0.5])
        self.assertEqual(f, [1.0, 0.0])
        for bad in [
            block.replace("0 1 0 0", "0 0 1 0"),
            block.split("# END")[0],
            block.replace("ikp = 1", "ikp = 2"),
        ]:
            with self.assertRaises(ValueError):
                read_mokp_spinors(Rows(io.StringIO(bad)), 0, 1)

    def test_frame_stream(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "water-pos-1.xyz"
            path.write_text("1\n i = 0, time = 0, E = 0 \nH 0 1 2\n1\ni = 1, time = 1, E = 1\n")
            with patch.object(Path, "read_text", side_effect=AssertionError):
                frames = _xyz_frames(path)
                np.testing.assert_array_equal(next(frames)[4], [[0, 1, 2]])
                with self.assertRaisesRegex(ValueError, "step 1"):
                    next(frames)
