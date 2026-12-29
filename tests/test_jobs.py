import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vibe_cp2k.active import dimensions, worker_command
from vibe_cp2k.embedding import natural
from vibe_cp2k.fields import SOLVERS
from vibe_cp2k.job_panel import compare
from vibe_cp2k.live import last_xyz, snapshot, stage, workspace


class Jobs(unittest.TestCase):
    def test_workspace_is_not_scratch(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            scratch = folder / "scratch"
            scratch.mkdir()
            q = SimpleNamespace(
                status=lambda job, tail: {
                    "id": job,
                    "program": "cp2k",
                    "state": "completed",
                    "cwd": str(folder),
                    "workdir": str(scratch),
                }
            )
            self.assertEqual(workspace(q, "a"), (folder, "completed"))

    def test_partial_records(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "calculation.out").write_text(
                " Step Update method Time Convergence Total energy Change\n"
                " ----\n 2 DIIS/Diag. 0.1 0.5 0.02 -3.2 -1.0E-4\n\n"
                " 1 H 0 0 0 0 0\n MD| Pressure [bar] 0.32 0.34\n"
            )
            (folder / "t.ener").write_text("1 0.5 0 298 -1.3 -2 0.1\n2 1.0 0 310 -1.9 -2.0")
            (folder / "t.cell").write_text("1 0.5 2 0 0 0 3 0 0 0 4 24\n")
            file = folder / "t-pos-1.xyz"
            file.write_text("1\nstep 1\nH 0 0 0\n1\nstep 2\nH 0")
            (folder / "incomplete.tmp.01.qvf").write_bytes(b"x")
            s = snapshot(folder)
            self.assertEqual(
                (s["iteration"], s["temperature"], s["pressure"], s["volume"]), (2, 298, 0.32, 24)
            )
            self.assertEqual(s["files"], [file.name])
            self.assertEqual(last_xyz(file), b"1\nstep 1\nH 0 0 0\n")

    def test_isolated_restart(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            dest = folder / "next"
            source = folder / "calculation-1.restart"
            text = ' PROJECT_NAME "calculation"\n RUN_TYPE MD\n STEPS 50\n STEP_START_VAL 40\n'
            source.write_text(text)
            (folder / "calculation-RESTART.kp").write_bytes(b"kp")
            (folder / "calculation-RESTART.wfn").symlink_to(source)
            (folder / "calculation.out").write_text("old")
            (folder / "calculation-pos-1.xyz").write_text(
                "1\n i = 40, time = 20.0, E = 0\nH 0 0 0\n"
            )
            (folder / "calculation-1.cell").write_text("40 20 1 0 0 0 1 0 0 0 1 1\n")
            stage(folder, dest, 8)
            self.assertEqual(source.read_text(), text)
            self.assertIn("STEPS 8\n", (dest / "calculation.inp").read_text())
            self.assertEqual(
                sorted(p.name for p in dest.iterdir()),
                ["calculation-RESTART.kp", "calculation.inp", "checkpoint.cell", "checkpoint.xyz"],
            )
            source.write_text(text + "  FILENAME ../run\n")
            with self.assertRaises(ValueError):
                stage(folder, dest, 10)

    def test_natural_orbitals(self):
        d = np.array([[1.2, -0.3], [-0.3, 0.8]])
        f, u = natural(d)
        np.testing.assert_allclose((u * f) @ u.T, d)
        self.assertGreater(f[0], f[1])
        for bad in (d + 2, d + 0.1, [[1, 0], [1, 1]]):
            with self.assertRaises(ValueError):
                natural(bad)

    def test_commands(self):
        for solver in SOLVERS[1:]:
            command = list(map(str, worker_command(solver, "# vibe-cp2k determinants = 100")))
            self.assertIn("casci.npz", command)
            self.assertEqual("vibe" in command, solver.startswith("vibe-qc"))
            self.assertEqual("pyscf" in command, solver == "PySCF SCI")
            self.assertEqual("--determinants" in command, solver in ("vibe-qc SCI", "Native SCI"))
        with self.assertRaises(ValueError):
            dimensions(9, 2, "Qiskit VQE")

    def test_comparison(self):
        ref = {
            "reference": "input",
            "solver": "FCI",
            "energy": -1.0,
            "spin2": 0.0,
            "occupations": [1.98, 0.02],
        }
        text = compare([ref, dict(ref, solver="SCI", energy=-0.999)])
        self.assertIn("Δ 1 mHa", text)
        with self.assertRaises(ValueError):
            compare([ref, dict(ref, reference="other")])
