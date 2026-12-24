"""Dispatch paired position and cell files to either supported QVF API."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vibe_cp2k.trajectory import import_positions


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
