"""Reference identities for optional native outputs and trajectory analysis."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vibe_cp2k import coupling, pw_fields, runtime
from vibe_cp2k.embedding import pair_statistics
from vibe_cp2k.forcefield import cap_factor
from vibe_cp2k.streaming import stream_md


class CoupledFields(unittest.TestCase):
    def test_distance_profile(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "pos.xyz"
            path.write_text(
                "".join(
                    f"2\n i = {i}, time = {i}, E = 0\n H 0 0 0\n H {r} 0 0\n"
                    for i, r in enumerate([9.5, 0.5, 1.5, 3.8])
                )
            )

            def run(**options):
                return stream_md(
                    path,
                    "distance",
                    cell=(np.eye(3) * 10).tolist(),
                    interval=[0, 3],
                    bins=3,
                    **options,
                )

            p = run(atoms=[1, 2], block=1)
            self.assertEqual(p, run(atoms=[1, 2], block=4))
            self.assertEqual(p["counts"], [2, 1, 0])
            self.assertAlmostEqual(
                p["free_energy_kJ_mol"][1], 0.00831446261815324 * 300 * np.log(2)
            )
            self.assertIsNone(p["free_energy_kJ_mol"][2])
            self.assertEqual(run(atoms=[1, 2], start=1, stop=3)["counts"], [1, 1, 0])
            for kwargs in ({"atoms": [1, 1]}, {"atoms": [2, 3]}, {"atoms": [1, 2], "kelvin": 0}):
                with self.assertRaises(ValueError):
                    run(**kwargs)

    def test_covalent_boundary(self):
        x = np.array([[0, 0, 0], [8.46, 0, 0]])
        cell = np.eye(3) * 10
        self.assertAlmostEqual(cap_factor((1, 2), ["C", "C"], x, cell, "XYZ"), 1.54 / 1.09)
        with self.assertRaises(ValueError):
            cap_factor((1, 2), ["C", "C"], x, cell, "NONE")
        with self.assertRaises(ValueError):
            cap_factor((1, 2), ["Fe", "C"], x, cell, "XYZ")

    def test_charge_transfer(self):
        spins = np.array([np.eye(2) / 2] * 2)
        g = np.zeros((2,) * 4)
        g[0, 0, 0, 0] = g[1, 1, 1, 1] = 1
        for t in (g, np.array([0 * g, g / 2, 0 * g])):
            stats = pair_statistics(spins, t)
            np.testing.assert_allclose(stats["occupation_covariance"], [[1, -1], [-1, 1]])
            np.testing.assert_allclose(stats["pair_entropy_nats"], np.log(2))

    def test_grid_axis_order(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            path = folder / pw_fields.FILE
            with path.open("wb") as f:
                np.array([712, 1, 1, 0, 1, 1, 1, 2, 3, 4], "<i4").tofile(f)
                np.array([0, 0, 0, 1, -1, 2, *range(24)], "<f8").tofile(f)
            grid, _, energies, occ, data = pw_fields.read(folder)
            self.assertEqual(grid, [1, 1, 1])
            self.assertEqual((energies.item(), occ.item()), (-1, 2))
            self.assertEqual(data.shape, (1, 2, 3, 4))
            self.assertEqual(data[0, 1, 1, 2], 15)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                pw_fields.read(folder)

    def test_mimic(self):
        deck = "RUN_TYPE MIMIC\n" + coupling.MARKER + "1 0.1\n"
        params = coupling.settings(deck)
        self.assertEqual(params, (1, 0.1))
        for bad in (deck + deck, deck.replace("MIMIC", "MD"), deck.replace("0.1", "inf")):
            with self.assertRaises(ValueError):
                coupling.settings(bad)
        with TemporaryDirectory() as work:
            path = Path(work) / "mimic.frames"
            start = f"1 {0.1 / coupling.AU_FS} 10 0 0 0 10 0 0 0 10\n"
            atom = "1 0 1 2 3 4 5 6 7 8\n"
            record = start + "3 -1 0\n" + atom + "4 -2 0\n" + atom
            path.write_text(record)
            self.assertEqual([row[1] for row in coupling.frames(path, params)], [3, 4])
            for bad in (record + atom, record.replace("4 -2", "6 -2"), record[:-4]):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    list(coupling.frames(path, params))

    def test_optional_build(self):
        with (
            TemporaryDirectory() as work,
            patch.dict(os.environ, {"CP2K_ROOT": work, "CP2K_TBLITE_EXECUTABLE": ""}),
        ):
            root = Path(work)
            path = root / "cpu-tblite/cp2k.psmp"
            path.parent.mkdir()
            path.touch(mode=0o700)
            inp = root / "calculation.inp"
            inp.write_text(" GFN_TYPE TBLITE\n")
            with patch.object(
                runtime.subprocess, "check_output", return_value="cp2kflags: parallel tblite"
            ):
                self.assertEqual(runtime.engine(inp), path)
            with (
                patch.object(
                    runtime.subprocess, "check_output", return_value="cp2kflags: parallel"
                ),
                self.assertRaisesRegex(ValueError, "TBLite"),
            ):
                runtime.engine(inp)
