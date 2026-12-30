"""Reject ambiguous state assignments, incompatible spin populations and damaged pair tables."""

import unittest

import numpy as np

from vibe_cp2k.active import dimensions, worker_command
from vibe_cp2k.delta_scf import report_mom
from vibe_cp2k.embedding import validate_state
from vibe_cp2k.nto import pairs


class StateTests(unittest.TestCase):
    def test_native_nto_rows(self):
        log = """TDDFPT run converged
Transition dipole (a.u.)
  STATE NR. 2     6.504 eV
  Particle-Hole state: 1  Spin:2 Eigenvalue: 0.99 Sum Eigv: 0.99
  Particle-Hole state: 2  Spin:1 Eigenvalue: 0.01 Sum Eigv: 1.0"""
        states = [{}, {"energy_eV": 6.504}]
        result = pairs(log, states)
        self.assertEqual([x["spin"] for x in result[2]], [2, 1])
        for old, new in (
            ("6.504", "6.7"),
            ("state: 2", "state: 3"),
            ("0.01", "0.2"),
            ("Spin:2", "Spin:3"),
        ):
            with self.assertRaises(ValueError):
                pairs(log.replace(old, new), states)

    def test_mom_reference(self):
        body = "# vibe-cp2k MOM = Reference\nUKS T\nCHARGE 0\n"
        log = "SCF run converged"
        mom = (
            body.replace("Reference", "Beta")
            + "SCF_GUESS RESTART\n&MOM ON\n DEOCC_BETA 3\n OCC_BETA 5\n&END MOM\n"
        )
        with self.assertRaises(ValueError):
            report_mom(mom, log)
        result = report_mom(mom, log + "\n MOM enabled")
        self.assertEqual(result["mom_to"], 5)
        self.assertEqual(result["mom_reference"], report_mom(body, log)["mom_reference"])
        self.assertNotEqual(
            result["mom_reference"],
            report_mom(body.replace("CHARGE 0", "CHARGE 1"), log)["mom_reference"],
        )

    def test_doublet(self):
        self.assertEqual(dimensions(3, 3, mult=2, unrestricted=True), 9)
        for solver in ("vibe-qc CASCI", "PySCF FCI", "Qiskit VQE"):
            self.assertIn("--uhf", worker_command(solver, "UKS T\n"))
        with self.assertRaises(ValueError):
            dimensions(3, 3)
        d = np.zeros((2, 2, 2))
        d[0, 0, 0] = 1
        g = np.zeros((3, 2, 2, 2, 2))
        state = {
            "rdm1": d,
            "rdm1s": d,
            "h1": -d,
            "rdm2": g,
            "eri": g,
            "energy": np.array(-1.0),
            "inactive": np.array(0.0),
            "determinants": np.array(2),
            "spin_square": np.array(0.75),
            "projected_residual": np.array(0.0),
        }
        inp = "MULTIPLICITY 2\nACTIVE_ELECTRONS 1\nACTIVE_ORBITALS 2"
        log = "ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -1.0\nPROGRAM ENDED AT"
        self.assertEqual(validate_state(state, inp, log)["spin_electrons"], [1, 0])
        for corrupted in ({"rdm1s": d[::-1]}, {"rdm2": g + 0.2}, {"rdm1": d * 2}):
            with self.assertRaises(ValueError):
                validate_state(state | corrupted, inp, log)


class SocketWorker(unittest.TestCase):
    def test_batch_launcher_and_native_client_have_distinct_rank_environments(self):
        from vibe_cp2k.active import worker_environment

        batch = {
            "SLURM_PROCID": "0",
            "SLURM_LOCALID": "0",
            "SLURM_STEP_ID": "batch",
            "SLURM_STEP_NUM_TASKS": "8",
            "SLURM_JOB_ID": "30",
            "CUDA_VISIBLE_DEVICES": "2",
            "OMP_NUM_THREADS": "4",
        }
        original = batch.copy()
        worker = worker_environment(["/usr/bin/srun", "cp2k.psmp"], batch)
        self.assertEqual(
            worker, {"OMP_NUM_THREADS": "1", "SLURM_JOB_ID": "30", "CUDA_VISIBLE_DEVICES": "2"}
        )
        self.assertEqual(batch, original)
        for step in ("batch", "batch.0", "extern"):
            self.assertEqual(worker_environment(["cp2k"], batch | {"SLURM_STEP_ID": step}), worker)
        numeric = batch | {"SLURM_STEP_ID": "1"}
        self.assertEqual(worker_environment(["cp2k"], numeric), numeric | {"OMP_NUM_THREADS": "1"})
