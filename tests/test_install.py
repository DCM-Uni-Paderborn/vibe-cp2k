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
