"""Check GPU routing without assuming hardware on the CI runner."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from vibe_cp2k import gpu, runtime
from vibe_cp2k.generator import build


class GPU(unittest.TestCase):
    def setUp(self):
        self.visible = [("GPU-b", "H100"), ("GPU-a", "H100")]

    def test_device_order_and_sharing(self):
        env = {"OMPI_COMM_WORLD_LOCAL_RANK": "1", "SLURM_LOCALID": "0"}
        self.assertEqual(gpu.assignment("per-rank", 2, env, self.visible), (1, "GPU-a", "H100"))
        for rank in range(4):
            self.assertEqual(
                gpu.assignment("shared", 4, {"SLURM_LOCALID": str(rank)}, self.visible[:1]),
                (rank, "GPU-b", "H100"),
            )
        self.assertEqual(gpu.local_rank({}, 1), 0)

    def test_slurm_task_binding(self):
        env = {
            "SLURM_LOCALID": "1",
            "SLURM_TRES_BIND": "gres/gpu:single:1",
            "SLURM_JOB_GPUS": "2,5",
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NTASKS": "2",
        }
        self.assertEqual(gpu.assignment("per-rank", 2, env, self.visible[:1]), (1, "GPU-b", "H100"))
        multi = dict(env, SLURM_JOB_NUM_NODES="2", SLURM_NTASKS="4", SLURM_NTASKS_PER_NODE="2")
        self.assertEqual(
            gpu.assignment("per-rank", 2, multi, self.visible[:1]), (1, "GPU-b", "H100")
        )
        with self.assertRaises(ValueError):
            gpu.assignment("per-rank", 2, dict(multi, SLURM_NTASKS_PER_NODE="1"), self.visible[:1])
        for changes in (
            {"SLURM_JOB_GPUS": "2,2"},
            {"SLURM_JOB_GPUS": "5"},
            {"SLURM_JOB_NUM_NODES": "2"},
            {"SLURM_NTASKS": "4"},
            {"SLURM_JOB_GPUS": ""},
            {"SLURM_TRES_BIND": "gres/gpu:none"},
            {"OMPI_COMM_WORLD_LOCAL_RANK": "0"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gpu.assignment("per-rank", 2, env | changes, self.visible[:1])
        with self.assertRaises(ValueError):
            gpu.assignment("per-rank", 2, env, self.visible)

    def test_invalid_assignments(self):
        for env in ({}, {"MPI_LOCALRANKID": "2"}, {"SLURM_LOCALID": "-1"}, {"SLURM_LOCALID": "x"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                gpu.assignment("shared", 2, env, self.visible[:1])
        for mode, devices in (
            ("shared", []),
            ("shared", self.visible),
            ("per-rank", self.visible[:1]),
            ("per-rank", self.visible[:1] * 2),
            ("all", self.visible),
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                gpu.assignment(mode, 2, {"SLURM_LOCALID": "0"}, devices)
        with self.assertRaisesRegex(ValueError, "A100"):
            gpu.assignment("shared", 1, {}, self.visible[:1], "A100")
        with self.assertRaises(ValueError):
            gpu.device_count("shared", 0)

    def test_directives(self):
        self.assertIsNone(gpu.layout("# arbitrary text GPU_LAYOUT shared"))
        self.assertIsNone(gpu.layout("BASIS_SET X # VIBE_CP2K GPU_LAYOUT shared"))
        with (
            patch("vibe_cp2k.generator._build", return_value="&GLOBAL\n&END GLOBAL\n"),
            patch("vibe_cp2k.physics.inspect"),
        ):
            self.assertIsNone(gpu.layout(build(None, {})))
            for choice, mode in gpu.LAYOUTS.items():
                self.assertEqual(gpu.layout(build(None, {"gpu_layout": choice})), mode)
        for arg in ("", "off", "per-rank\n# VIBE_CP2K GPU_LAYOUT shared", "shared extra"):
            with self.assertRaises(ValueError):
                gpu.layout(f"{gpu.DIRECTIVE} {arg}")

    def test_launch_before_cp2k(self):
        command = ["cp2k.psmp", "-i", "a b.inp"]
        with (
            patch.object(
                sys,
                "argv",
                ["gpu.py", "--layout", "per-rank", "--ranks-per-node", "2", "--", *command],
            ),
            patch.dict(os.environ, {"SLURM_LOCALID": "1"}, clear=True),
            patch.object(gpu, "devices", return_value=self.visible),
            patch.object(os, "execvp") as execute,
        ):
            gpu.main()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-a")
            execute.assert_called_once_with(command[0], command)

    def test_plan_launches_wrapper_inside_mpi(self):
        with (
            patch.object(runtime.Plan, "validate"),
            patch.object(runtime, "ENGINE", Path("cp2k.psmp")),
            patch.object(runtime, "engine", return_value="cp2k.psmp"),
            patch.object(runtime, "mpi_command", return_value=["mpiexec", "-n", "2"]),
            patch.object(runtime, "input_text", return_value="# VIBE_CP2K GPU_LAYOUT shared"),
            patch("vibe_cp2k.provenance.record_md", return_value=None),
            patch.dict(os.environ, {"VQ_CPUS": "2"}),
            patch.object(os, "execve") as execute,
        ):
            runtime.Plan(2, 1).launch("a.inp", "a.out", convert=False)
            cmd = execute.call_args.args[1]
            self.assertEqual(cmd[:4], ["mpiexec", "-n", "2", sys.executable])
            self.assertEqual(Path(cmd[6]).name, "gpu.py")
            self.assertEqual(
                cmd[7:],
                [
                    "--layout",
                    "shared",
                    "--ranks-per-node",
                    "2",
                    "--",
                    "cp2k.psmp",
                    "-i",
                    "a.inp",
                    "-o",
                    "a.out",
                ],
            )
