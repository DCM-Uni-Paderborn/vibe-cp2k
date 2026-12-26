"""Contracts for native CP2K results from the Sketcher queue."""

import hashlib
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vibe_cp2k.live import snapshot
from vibe_cp2k.queue_adapter import results
from vibe_cp2k.sketch_results import _deck, _frames, export

FRAME = """ ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -4.25
 2
Lattice="1 0 0 0 2 0 0 0 3" Properties=species:S:1:pos:R:3 pbc="T T T" Step=1 Time=0.000 Energy=-4.25
 Si 0 0 0
 Si 0.1 0.2 0.3
"""


class NativeSketcher(unittest.TestCase):
    def test_digest_uses_original_name_and_content(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            path = folder / "si_cp2k_pbe_dzvp-molopt-sr-gth_opt_mp2x2x2_cell.inp"
            raw = f"  PROJECT {path.stem}\n  RUN_TYPE CELL_OPT\n"
            name = "vsk_" + hashlib.sha256(raw.encode()).hexdigest()[:32]
            text = raw.replace(path.stem, name)
            path.write_bytes(text.encode())
            self.assertEqual(_deck(folder, name, "CELL_OPT"), text)
            with self.assertRaises(ValueError):
                _deck(folder, name, "ENERGY")
            path.write_bytes((text + "# changed\n").encode())
            with self.assertRaises(ValueError):
                _deck(folder, name, "CELL_OPT")
            path.unlink()
            target = folder / "file"
            target.write_bytes(text.encode())
            path.symlink_to(target)
            with self.assertRaises(ValueError):
                _deck(folder, name, "CELL_OPT")

    def test_optimization_keeps_cells_and_energies(self):
        next_frame = (
            FRAME.replace("Step=1", "Step=2").replace("-4.25", "-4.3").replace("0 0 3", "0 0 4")
        )
        a, b = list(_frames(FRAME + next_frame, ["Si", "Si"], True))
        np.testing.assert_array_equal(a[0][1], [0.1, 0.2, 0.3])
        self.assertEqual((a[1][2, 2], b[1][2, 2]), (3, 4))
        self.assertEqual((a[2], b[2]), (-4.25, -4.3))

    def test_reject_inconsistent_frames(self):
        for text in [
            FRAME + FRAME,
            FRAME.replace("Si", "C", 1),
            FRAME.replace("T T T", "F F F"),
            FRAME.replace("0.3", "nan"),
            FRAME.replace("0 0 3", "0 0 0"),
            FRAME.replace("Energy=-4.25", "Energy=2"),
            FRAME.split(" Si 0.1")[0],
            FRAME + " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -4.26\n",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(_frames(text, ["Si", "Si"], True))

    def test_explicit_and_partial_jobs_do_not_pick_up_other_results(self):
        with (
            tempfile.TemporaryDirectory() as work,
            chdir(work),
            patch("vibe_cp2k.sketch_results.export") as native,
        ):
            Path("cp2k.out").write_text(FRAME)
            self.assertEqual(snapshot(Path.cwd())["energy"], -4.25)
            results(Path("missing.inp"), Path("missing.out"))
            Path("calculation.inp").touch()
            results()
            self.assertNotIn("energy", snapshot(Path.cwd()))
            native.assert_not_called()
            Path("calculation.inp").unlink()
            results()
            native.assert_called_once_with(Path("cp2k.out"))

    def test_original_and_existing_archive_untouched(self):
        with tempfile.TemporaryDirectory() as work:
            log = Path(work) / "cp2k.out"
            log.write_text(" GLOBAL| Project name vsk_" + "9" * 32 + "\n GLOBAL| Run type ENERGY\n")
            target = log.with_suffix(".qvf")
            target.write_bytes(b"old")
            export(log)
            self.assertEqual(target.read_bytes(), b"old")


class NativeOrbitals(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "water_cp2k_pbe_dzvp_opt.inp"
        self.enable = "FORCE_EVAL/DFT/PRINT/"
        self.enterContext(patch.dict("os.environ", {"VIBE_CP2K_NATIVE_ORBITALS": "occupied"}))

    def deck(self, run, *, mesh=False):
        original = (
            f"&GLOBAL\n  PROJECT {self.path.stem}\n  RUN_TYPE {run}\n&END GLOBAL\n"
            "&FORCE_EVAL\n  METHOD QUICKSTEP\n  &DFT\n"
            + ("    &KPOINTS\n    &END KPOINTS\n" if mesh else "")
            + "  &END DFT\n&END FORCE_EVAL\n"
        )
        name = "vsk_" + hashlib.sha256(original.encode()).hexdigest()[:32]
        self.path.write_text(original.replace(self.path.stem, name))
        return self.path.read_bytes()

    def test_isolated_print_copy_preserves_native_deck_and_final_evaluation(self):
        from vibe_cp2k.sketch_orbitals import stage

        original = self.deck("GEO_OPT")
        paths = {self.enable + "MO_MOLDEN/NLUMO"}
        staged = stage(self.path, paths=paths)
        self.assertIn("&MO_MOLDEN ON", staged.read_text())
        self.assertIn("GEO_OPT 1", staged.read_text())
        self.assertIn("ADD_LAST SYMBOLIC", staged.read_text())
        self.assertEqual(self.path.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            stage(self.path, paths=paths)

    def test_bloch_export_and_old_build(self):
        from vibe_cp2k.sketch_orbitals import stage

        self.deck("ENERGY", mesh=True)
        paths = {self.enable + "MO_KP/AO_EXPORT_TYPE"}
        self.assertEqual(stage(self.path, paths=set()), self.path)
        with patch.dict("os.environ", {"VIBE_CP2K_NATIVE_ORBITALS": "off"}):
            self.assertEqual(stage(self.path, paths=paths), self.path)
        text = stage(self.path, paths=paths).read_text()
        self.assertIn("FILENAME =calculation.mokp", text)
        self.assertIn("AO_EXPORT_TYPE GTO_BASIS", text)
        self.assertNotIn("ADD_LAST", text)

    def test_no_unverified_execution_or_orbital_overwrite(self):
        from vibe_cp2k.sketch_orbitals import stage

        paths = {self.enable + "MO_MOLDEN/NLUMO"}
        self.deck("ENERGY")
        (self.root / "calculation.molden").symlink_to("missing")
        with self.assertRaises(FileExistsError):
            stage(self.path, paths=paths)
        self.path.write_text(self.path.read_text() + "# changed\n")
        with self.assertRaisesRegex(ValueError, "unique matching"):
            stage(self.path, paths=paths)

    def test_large_log_validated_through_eof(self):
        from vibe_cp2k.sketch_results import _scan

        log = self.root / "cp2k.out"
        summary = self.root / "small.out"
        self.deck("ENERGY")
        project = self.path.read_text().split("PROJECT ")[1].split()[0]
        with log.open("w") as out:
            out.write(
                " CP2K| version string: CP2K version 2026.2\n"
                f" GLOBAL| Project name {project}\n GLOBAL| Run type ENERGY\n"
            )
            for _ in range(520):
                out.write("x" * 65536 + "\n")
            out.write(
                " SCF run converged in 5 steps\n"
                " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -4.25\n"
                " PROGRAM ENDED AT 12:00\n"
            )
        self.assertGreater(log.stat().st_size, 32 * 1024 * 1024)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("bulk read")):
            name, run, _, proof, end = _scan(log, summary)
        self.assertEqual((name, run), (project, "ENERGY"))
        self.assertIn("-4.25", proof)
        self.assertIn("PROGRAM ENDED", end)
        self.assertLess(summary.stat().st_size, 1024)
        with log.open("a") as out:
            out.write(" [ABORT]\n")
        with self.assertRaisesRegex(ValueError, "Unsuccessful"):
            _scan(log, summary)

    def test_symbolic_final_step_is_distinct_from_previous_orbital(self):
        from vibe_cp2k.sketch_results import _orbital_files

        out = self.root / "out"
        out.mkdir()
        for source in (0, 1, "l"):
            (self.root / f"p-orbitals-1_{source}.mokp").write_text(str(source))
        _orbital_files(self.root, out, "p", 2, True)
        self.assertEqual((out / "p-orbitals-1_1.mokp").read_text(), "1")
        self.assertEqual((out / "p-orbitals-1_2.mokp").read_text(), "l")
