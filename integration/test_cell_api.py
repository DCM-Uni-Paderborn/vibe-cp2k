"""Dispatch paired position and cell files to either supported QVF API."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vibe_cp2k.trajectory import import_positions, pack


class CellApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.log = base / "calculation.out"
        self.log.write_text("CELL| Periodicity XYZ\nMD| Ensemble Type NPT_F")
        self.xyz = base / "calculation-pos-1.xyz"
        self.cell = base / "calculation-1.cell"
        self.cell.touch()
        self.out = base / "trajectory.qvf"

    def run_with(self, convert):
        with patch("vibe_cp2k.trajectory.import_cp2k_xyz", convert):
            return import_positions(self.log, self.xyz, self.out)

    def test_md_uses_outer_cell_even_without_periodicity_in_log(self):
        from vibeviewer.qvf import QVFReader

        self.log.write_text("GLOBAL| Run type MD\n")
        self.xyz.write_text(
            "1\n i = 0, time = 0, E = -1\n He 0 0 0\n1\n i = 100, time = 50, E = -2\n He 1 1 1\n"
        )
        self.cell.write_text(
            "# Step Time Cell Volume\n0 0 3 0 0 0 3 0 0 0 3 27\n100 50 4 0 0 0 4 0 0 0 4 64\n"
        )
        for axes, expected in (
            ("XYZ", (True,) * 3),
            ("XY", (True, True, False)),
            ("NONE", (False,) * 3),
        ):
            body = (
                "&FORCE_EVAL\n &QMMM\n  &CELL\n   PERIODIC NONE\n  &END\n &END\n"
                f" &subsys\n  &cell\n   periodic {axes} ! outside\n  &end\n &end\n&END\n"
            )
            out = self.out.with_name(axes + ".qvf")
            pack(self.log, self.xyz, out, positions_only=True, body=body)
            with QVFReader(out) as reader:
                self.assertEqual(tuple(reader.read_structure().pbc), expected)
                if any(expected):
                    self.assertEqual(reader.read_structure().lattice_vectors[0][0], 4)
                    self.assertIn("lattice", reader.get_section("trajectory").members)

    def test_native_cell_file(self):
        def convert(xyz, out, *, cell, cell_format, log):
            return xyz, out, cell, cell_format, log

        self.assertEqual(
            self.run_with(convert), (self.xyz, self.out, self.cell, "cp2k-cell", self.log)
        )

    def test_existing_local_extension(self):
        def convert(xyz, out, *, cell, cell_format, cell_history):
            return cell, cell_format, cell_history

        self.assertEqual(self.run_with(convert), (self.log, "cp2k-out", self.cell))

    def test_no_silent_fallback_to_static_cell(self):
        def convert(xyz, out, *, cell, cell_format):
            self.fail("Refuse to import a time-dependent box as a fixed cell")

        with self.assertRaisesRegex(ValueError, "cannot import"):
            self.run_with(convert)
        self.cell.unlink()
        with self.assertRaisesRegex(ValueError, "matching cell"):
            self.run_with(convert)
