"""Protocol selection and portable records for the independent CP2K extensions."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vibe_cp2k import response_io as io
from vibe_cp2k.schema import read_xml


class ResponseProtocol(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_broken_auxiliary_executable_preserves_main_editor(self):
        main = {"paths": {io.BSE: 0}, "entries": [{}]}
        broken = self.root / "broken"
        broken.write_text("#!/bin/sh\nexit 1\n")
        broken.chmod(0o700)
        with patch.object(io, "response_build", return_value=broken):
            io.add_schema(main, self.root)
        self.assertIn("response_error", main)
        self.assertEqual(list(main["response_engines"].values()), [["bse"]])

    def test_partial_xml(self):
        xml = self.root / "input.xml"
        xml.write_text("""<CP2K_INPUT><SECTION><NAME>GLOBAL</NAME>
        <KEYWORD><NAME>RUN_TYPE</NAME></KEYWORD></SECTION>
        <SECTION><NAME>FORCE_EVAL</NAME><SECTION><NAME>DFT</NAME>
        <SECTION><NAME>AO_RESPONSE</NAME>
        <KEYWORD><NAME>TASK</NAME><DATA_TYPE kind="keyword"><ENUMERATION>
        <ITEM><NAME>EXPORT</NAME></ITEM><ITEM><NAME>FOCK</NAME></ITEM>
        <ITEM><NAME>FORCE</NAME></ITEM></ENUMERATION></DATA_TYPE></KEYWORD>
        <KEYWORD><NAME>INPUT_FILE_NAME</NAME></KEYWORD>
        <KEYWORD><NAME>OUTPUT_FILE_NAME</NAME></KEYWORD>
        <KEYWORD><NAME>GRID_FILE_NAME</NAME></KEYWORD>
        </SECTION></SECTION></SECTION></CP2K_INPUT>""")
        data = read_xml(xml)
        self.assertEqual(io.supported(data), {"ao"})
        data["paths"][io.BSE] = 1
        data["paths"][io.AO + "FIELD_FILE_NAME"] = 1
        self.assertEqual(io.supported(data), {"ao", "bse", "dfet"})
        data["entries"][data["paths"][io.AO + "TASK"]]["options"].pop("FOCK")
        self.assertEqual(io.supported(data), {"bse"})

    def test_legacy_and_native_selection(self):
        folder = self.root / "bin"
        folder.mkdir()
        main = folder / "cp2k"
        main.write_bytes(b"CP2K_AO_RESPONSE CP2K_BSE_VECTORS DFET_KERNEL")
        main.chmod(0o700)
        with patch.dict(
            os.environ, {"CP2K_RESPONSE_EXECUTABLE": "", "CP2K_RESPONSE_PROTOCOL": "auto"}
        ):
            result = io._capabilities(
                str(main), "special", ("auto",), ((str(main), ()), ("special", ("ao",)))
            )
            self.assertEqual(result["ao"], {"executable": "special", "protocol": "native"})
            self.assertEqual(result["dfet"]["protocol"], "legacy")
            self.assertEqual(result["bse"]["protocol"], "legacy")
            with patch.object(io, "capabilities", return_value=result):
                self.assertEqual(io.input_engine("&AO_RESPONSE\n TASK FOCK"), Path("special"))
                with self.assertRaisesRegex(ValueError, "compatible"):
                    io.input_engine("PRINT_SIGNED_VECTORS T")
                cmd, env = io.bse_command(
                    ["exe", "-i", "run.inp"], {"CP2K_AO_RESPONSE": "EXPORT"}, "&BSE"
                )
                self.assertEqual(cmd[0], str(main))
                self.assertEqual(env, {"CP2K_BSE_VECTORS": "1"})
        with patch.dict(os.environ, {"CP2K_RESPONSE_PROTOCOL": "native"}):
            self.assertFalse(io._capabilities(str(main), str(main), ("native",), ()))

    def test_bse_request_and_input_integrity(self):
        text = "&BSE\n TDA T\n&END BSE\n"
        self.assertEqual(io.signed_input(io.signed_input(text)).count("PRINT_SIGNED_VECTORS T"), 1)
        with self.assertRaises(ValueError):
            io.signed_input(text + text)
        with self.assertRaises(ValueError):
            io.signed_input(text.replace("TDA T", "PRINT_SIGNED_VECTORS F"))
        deck = self.root / "orig.inp"
        deck.write_text(text)
        with patch.object(io, "select_engine", return_value=(Path("/test"), "native")):
            cmd, env = io.bse_command(["old", "-i", str(deck)], {"CP2K_BSE_VECTORS": "1"}, text)
            self.assertIn("PRINT_SIGNED_VECTORS T", Path(cmd[2]).read_text())
            self.assertEqual(deck.read_text(), text)
            self.assertEqual(env, {})

    def test_reference_and_fock_records(self):
        path = self.root / "response-matrices.dat"
        path.write_text("CP2K_AO_V1 2 2 2\n1 1\n" + "1 0 0 1\n" * 5)
        sizes, s, f, p = io.matrices(self.root)
        np.testing.assert_array_equal(sizes, [1, 1])
        np.testing.assert_array_equal(s, np.eye(2))
        self.assertEqual(f.shape, (2, 2, 2))
        np.testing.assert_array_equal(p, f)
        path.write_text("CP2K_FOCK_V1 2 1 1\n1 0 0 1\n")
        self.assertEqual(io.matrices(self.root, (1, 1, 2, 2)).shape, (1, 1, 2, 2))
        for record in ("1 2 0 1", "1 0 0 nan", "1 0 0", "1 0 0 1 9"):
            path.write_text(f"CP2K_FOCK_V1 2 1 1\n{record}\n")
            with self.assertRaises(ValueError):
                io.matrices(self.root, (1, 1, 2, 2))

    def test_grid_stream(self):
        grid = self.root / "response-grid.dat"
        raw = self.root / "response-grid.bin"
        prefix = "CP2K_GRID_V1 2 1 1 1 0.125\n1\n1 2 3 4\n5 6 7 8\n1 1 1\n9 10\n"
        grid.write_text(prefix + "END\n")
        io.pack_grid(self.root)
        np.testing.assert_array_equal(np.fromfile(raw, "i4", 4), [2, 1, 1, 1])
        np.testing.assert_allclose(np.fromfile(raw, "f8", 10, offset=16), [0.125, 1, *range(1, 9)])
        np.testing.assert_allclose(np.fromfile(raw, "f8", 2, offset=108), [9, 10])
        for tail in ("", "END\n12", "1 1 1\n9 10\nEND", "2 1 1\n0 1\nEND"):
            raw.unlink()
            grid.write_text(prefix + tail)
            with self.assertRaises(ValueError):
                io.pack_grid(self.root)

    def test_density_and_fourier(self):
        inp = io.native_input("&DFT\n&END DFT\n", "FORCE", field=True)
        self.assertIn("FIELD_FILE_NAME response-field.dat", inp)
        self.assertIn("INPUT_FILE_NAME response-density.dat", inp)
        self.assertNotIn("GRID_FILE_NAME", inp)
        with self.assertRaises(ValueError):
            io.native_input(inp, "EXPORT")
        a = np.eye(2)[None]
        io.write_density(self.root, np.stack([a, 2 * a]), 3 * a)
        self.assertEqual(
            (self.root / "response-density.dat").read_text().splitlines()[0],
            "CP2K_DENSITY_V1 2 1 2",
        )
        np.testing.assert_allclose(
            np.loadtxt(self.root / "response-density.dat", skiprows=1).reshape(3, 2, 2),
            np.stack([a[0], 2 * a[0], 3 * a[0]]),
        )
        io.write_field(self.root, [[0, 0, 1, 0.5]], [[1], [1], [2]])
        self.assertEqual(
            (self.root / "response-field.dat").read_text().splitlines()[0], "CP2K_FIELD_V1 1 2"
        )
        with self.assertRaises(ValueError):
            io.write_field(self.root, [[0, 0, 0, 0]], [[1]])
