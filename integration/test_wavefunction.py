"""Small regressions using self-contained CP2K wavefunctions, without stored grids."""

import unittest
from dataclasses import replace

import numpy as np
from test_editor import EXAMPLES, water
from vibeviewer.qvf import QVFReader
from vibeviewer.renderers.wavefunction import WavefunctionRenderer

from vibe_cp2k.generator import build


def renderer(reader):
    return WavefunctionRenderer(reader.get_section("wf"), reader)


class Wavefunctions(unittest.TestCase):
    def test_print_selection(self):
        for option, count in (("Occupied", 0), ("Occupied + 3 virtual", 3), ("All available", -1)):
            inp = build(water(), {"run": "ENERGY", "wavefunction": option})
            self.assertIn("&MO_MOLDEN ON", inp)
            self.assertIn("NLUMO " + str(count), inp)
            self.assertIn("NDIGITS 16", inp)
            self.assertNotIn("&MO_CUBES", inp)
        for option in ({"wavefunction": "Off"}, {"printing": "LOW"}, {"run": "GEO_OPT"}):
            self.assertNotIn("&MO_MOLDEN", build(water(), option))
        with QVFReader(EXAMPLES / "periodic-gto.qvf") as reader:
            self.assertNotIn("&MO_MOLDEN", build(reader.read_structure(), {"kmesh": "2 1 1"}))

    def test_gpw(self):
        with QVFReader(EXAMPLES / "water-gto.qvf") as reader:
            self.assertFalse(any(s.kind.startswith("volume.") for s in reader.sections))
            render = renderer(reader)
            wf = render.load()
            self.assertEqual(wf.occupation_semantics, "electron_occupation")
            np.testing.assert_array_equal(wf.occupations, [2, 2, 2, 2, 0, 0, 0])
            self.assertAlmostEqual(render.evaluate_density(n_per_dim=60)[2], 8, delta=0.02)
            _, elf = render.evaluate_elf(n_per_dim=30, convention="cp2k")
            self.assertTrue(np.all((elf >= 0) & (elf <= 1)))
            self.assertGreater(elf.max(), 0.9)

    def test_fractional_tail(self):
        with QVFReader(EXAMPLES / "water-gto.qvf") as reader:
            render = renderer(reader)
            wf = render.load()
            _, reference, _ = render.evaluate_density(n_per_dim=20)
            frac = np.array(wf.occupations, dtype=float) * 1e-4
            render._wf = replace(wf, occupations=frac)
            _, small, _ = render.evaluate_density(n_per_dim=20)
            np.testing.assert_allclose(small, reference * 1e-4, rtol=3e-7, atol=1e-14)

    def test_uks(self):
        with QVFReader(EXAMPLES / "oh-gto.qvf") as reader:
            render = renderer(reader)
            self.assertAlmostEqual(render.evaluate_spin_density(n_per_dim=45)[2], 1, delta=0.02)
            alpha, beta = (
                render.evaluate_elf(spin=channel, convention="cp2k", n_per_dim=25)[1]
                for channel in ("alpha", "beta")
            )
            self.assertGreater(np.max(np.abs(alpha - beta)), 0.01)

    def test_all_electron(self):
        with QVFReader(EXAMPLES / "gapw-gto.qvf") as reader:
            wf = renderer(reader).load()
            self.assertEqual(sum(wf.occupations), 10)

    def test_complete_gamma_only(self):
        with QVFReader(EXAMPLES / "periodic-gto.qvf") as reader:
            render = renderer(reader)
            wf = render.load()
            self.assertTrue(wf.gamma_only)
            _, rho, total = render.evaluate_density(n_per_dim=33)
            self.assertAlmostEqual(total, 8, delta=0.02)
            for axis in range(3):
                np.testing.assert_allclose(rho.take(0, axis), rho.take(-1, axis), atol=1e-11)
            render._wf = replace(wf, gamma_only=False)
            with self.assertRaisesRegex(ValueError, "single k-point"):
                render.evaluate_density(n_per_dim=20)
