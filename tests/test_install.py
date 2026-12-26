import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vibe_cp2k.discovery import commands, data_dir
from vibe_cp2k.runtime import main


class Installation(unittest.TestCase):
    def test_magnetic_settings_are_not_silently_discarded(self):
        from vibe_cp2k import generator

        with (
            patch.object(generator, "installed_fields", return_value=[]),
            patch.object(generator, "FIELDS", [{"options": []}]),
            self.assertRaisesRegex(ValueError, "SITE_MOMENT"),
        ):
            generator.options(
                {"method": "SIRIUS", "sirius_spin": "Noncollinear", "site_moments": "0 1 0"}
            )

    def test_sirius_schema_follows_the_selected_executable(self):
        from vibe_cp2k import runtime, schema

        with TemporaryDirectory() as work:
            folder = Path(work)
            main, other = folder / "main", folder / "special"
            for path in (main, other):
                path.touch(mode=0o700)
            moment = "FORCE_EVAL/PW_DFT/SITE_MOMENT"

            def emit(args, *, cwd, **kwargs):
                key = "SITE_MOMENT" if Path(args[0]) == other else "OTHER_KEY"
                text = (
                    "<CP2K_INPUT><SECTION><NAME>GLOBAL</NAME>"
                    "<KEYWORD><NAME>RUN_TYPE</NAME></KEYWORD></SECTION>"
                    "<SECTION><NAME>FORCE_EVAL</NAME><SECTION><NAME>PW_DFT</NAME>"
                    f"<KEYWORD><NAME>{key}</NAME></KEYWORD></SECTION></SECTION></CP2K_INPUT>"
                )
                (Path(cwd) / "cp2k_input.xml").write_text(text)

            def banner(args, **kwargs):
                return "cp2kflags: parallel" + (" sirius" if Path(args[0]) == other else "") + "\n"

            with (
                patch.multiple(runtime, ENGINE=main, SIRIUS=other, LOCAL=False),
                patch.multiple(schema, ENGINE=main, CACHE=folder, LOCAL=False),
                patch.object(schema.subprocess, "run", side_effect=emit),
                patch.object(runtime.subprocess, "check_output", side_effect=banner),
                patch.dict(os.environ, {"CP2K_SPINOR_EXECUTABLE": ""}),
            ):
                self.assertIn(moment, schema.catalog()["paths"])
                self.assertTrue(runtime.capabilities()["site_moments"])
                with patch.object(runtime, "SIRIUS", main):
                    self.assertNotIn(moment, schema.catalog()["paths"])
                    self.assertFalse(runtime.capabilities()["site_moments"])

    def test_cli_uses_distribution_version(self):
        with (
            patch("sys.argv", ["vibe-cp2k", "--version"]),
            patch("vibe_cp2k.runtime.metadata.version", return_value="1.2.3") as version,
            redirect_stdout(StringIO()) as output,
            self.assertRaises(SystemExit) as exit_status,
        ):
            main()
        version.assert_called_once_with("vibe-cp2k")
        self.assertEqual(exit_status.exception.code, 0)
        self.assertEqual(output.getvalue().strip(), "vibe-cp2k 1.2.3")

    def test_doctor_without_cp2k_or_apps(self):
        with TemporaryDirectory() as work:
            missing = Path(work) / "missing"
            with (
                patch("sys.argv", ["vibe-cp2k", "--doctor"]),
                patch("vibe_cp2k.diagnostics.version", return_value=None),
                patch.multiple(
                    "vibe_cp2k.runtime",
                    ENGINE=missing,
                    SIRIUS=missing,
                    TORCH=missing,
                    DATA=missing,
                    MPI=missing,
                ),
                redirect_stdout(StringIO()) as output,
            ):
                main()
            report = json.loads(output.getvalue())
            self.assertFalse(report["desktop_ready"])
            self.assertFalse(any(report["features"].values()))
            self.assertIn("cp2k", report["problems"])
            self.assertIsNone(report["cp2k"]["mpi_launcher"])
            self.assertIsNone(report["cp2k"]["routes"]["default"])
            self.assertIn("BASIS_MOLOPT", report["cp2k"]["missing_data"])

    def test_spinor_override_is_specific_to_mo_kp(self):
        from vibe_cp2k.runtime import ENGINE, engine

        with TemporaryDirectory() as work:
            inp = Path(work) / "calculation.inp"
            exe = Path(work) / "cp2k.psmp"
            with patch.dict(os.environ, CP2K_SPINOR_EXECUTABLE=str(exe)):
                inp.write_text("&MO_KP ON\n SPINORS F\n&END\n")
                self.assertEqual(engine(inp), ENGINE)
                inp.write_text("&MO_KP ON\n SPINORS T\n&END\n")
                with self.assertRaisesRegex(ValueError, "CP2K_SPINOR_EXECUTABLE"):
                    engine(inp)
                exe.touch(mode=0o755)
                self.assertEqual(engine(inp), exe)

    def test_find_versioned_binary_and_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            exe = root / "bin/cp2k.psmp"
            exe.touch()
            exe.chmod(0o755)
            (root / "bin/cp2k.popt").symlink_to(exe)
            data = root / "share/cp2k/data"
            data.mkdir(parents=True)
            for name in ("BASIS_MOLOPT", "GTH_POTENTIALS"):
                (data / name).touch()
            env = {"PATH": os.pathsep.join([".", str(exe.parent)])}
            self.assertEqual(commands(root, False, env)[0], exe)
            self.assertEqual(data_dir(exe, root, False, env), data)
            self.assertEqual(
                commands(root, True, dict(env, CP2K_EXECUTABLE="/missing/cp2k")),
                [Path("/missing/cp2k")],
            )
            self.assertEqual(data_dir(exe, root, False, dict(env, CP2K_DATA_DIR=str(root))), root)
