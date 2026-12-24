"""Recompute fields from QVF. Reference volumes were independently printed by CP2K."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_editor import EXAMPLES, water
from vibeviewer.app.helpers import _build_section_list
from vibeviewer.qvf import QVFReader
from vibeviewer.renderers.bloch import BlochWavefunctionRenderer

from vibe_cp2k.evaluate import Request, evaluate, export, frames, resolve
from vibe_cp2k.generator import build


class MeshAndTrajectory(unittest.TestCase):
    def test_select_print_keys(self):
        with QVFReader(EXAMPLES / "periodic-gto.qvf") as reader:
            st = reader.read_structure()
        for mesh, scheme in (("2 2 2", "MONKHORST-PACK"), ("0 0 0 2\n0 0 0.25 1", "GENERAL")):
            text = build(st, {"kmesh": mesh, "wavefunction": "Occupied + 3 virtual"})
            for keyword in (
                "&MO_KP ON",
                "AO_EXPORT_TYPE GTO_BASIS",
                "FULL_GRID T",
                "ADDED_MOS 3",
                "SCHEME " + scheme,
            ):
                self.assertIn(keyword, text)
            self.assertNotIn("&MO_MOLDEN", text)
        with self.assertRaises(ValueError):
            build(st, {"kmesh": "0 0 0 -1"})
        self.assertNotIn("&MO_MOLDEN", build(water(), {"run": "MD"}))
        for atoms, mesh, kind in ((water(), "", "MO_MOLDEN"), (st, "2 2 1", "MO_KP")):
            inp = build(atoms, {"kmesh": mesh, "run": "MD", "md_wavefunction": "Occupied"})
            self.assertIn("&" + kind + " ON", inp)
            self.assertIn("FILENAME orbitals", inp)

    def test_native_cube(self):
        for name, weights in (
            ("silicon-bloch", [0.125] * 8),
            ("water-weighted", [0.5, 0.25, 0.25]),
        ):
            with self.subTest(name=name), QVFReader(EXAMPLES / (name + ".qvf")) as reader:
                ren = BlochWavefunctionRenderer(reader.get_section("wf"), reader)
                data = ren.load()
                np.testing.assert_allclose(data.weights, weights)
                sid = next(s.id for s in reader.sections if s.kind == "volume.density")
                ref = reader.read_binary_member(sid, "data")
                n = len(ref) + 1
                _, rho, nel = ren.evaluate_density(n_per_dim=n)
                self.assertLess(
                    np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref), 2e-5
                )
                self.assertAlmostEqual(nel, 8, delta=0.01)
                for axis in range(3):
                    np.testing.assert_allclose(rho.take(0, axis), rho.take(-1, axis), atol=1e-8)
                data.weights[0] = 0
                with self.assertRaises(ValueError):
                    ren.evaluate_density(n_per_dim=10)

    def test_orbital_phase(self):
        with QVFReader(EXAMPLES / "water-weighted.qvf") as reader:
            renderer = BlochWavefunctionRenderer(reader.get_section("wf"), reader)
            data = renderer.load()
            before = renderer.evaluate_elf(n_per_dim=10, convention="cp2k")[1]
            data.coefficients *= np.exp(1j * np.arange(data.coefficients.shape[2]))[
                None, None, :, None
            ]
            after = renderer.evaluate_elf(n_per_dim=10, convention="cp2k")[1]
            np.testing.assert_allclose(before, after, atol=1e-6)

    def test_trajectory(self):
        for name, n in (("water-md-gto", 25), ("water-md-bloch", 4)):
            with self.subTest(name=name), QVFReader(EXAMPLES / (name + ".qvf")) as r:
                self.assertEqual(len(_build_section_list(r)), 2)
                section = r.get_section("trajectory")
                self.assertEqual(len(frames(section)), n)
                grids = []
                for i in [0, n - 1]:
                    wf = resolve(r, section, i)
                    grids.append(evaluate(r, wf, Request(grid=17))[1])
                self.assertFalse(np.array_equal(*grids))
                with self.assertRaises(ValueError):
                    resolve(r, section, n)
                links = frames(section)
                links[0], links[1] = links[1], links[0]
                with self.assertRaises(ValueError):
                    resolve(r, section, 0)

    def test_series_export(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "cubes"
            export(EXAMPLES / "water-md-gto.qvf", folder, Request(field="mo", grid=10, orbital=4))
            self.assertEqual(len(list(folder.glob("*.cube"))), 25)
            self.assertNotEqual(
                (folder / "mo-00000000.cube").read_bytes(),
                (folder / "mo-00000024.cube").read_bytes(),
            )
