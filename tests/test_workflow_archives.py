"""Portable QVF, resumable workflows and numerical controls."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vibe_cp2k import pipeline, qvf_output
from vibe_cp2k.automation import measurement, next_point
from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.embedding import pair_statistics
from vibe_cp2k.generator import bath
from vibe_cp2k.journal import Journal
from vibe_cp2k.optics import contacts, projection
from vibe_cp2k.pw_series import fermi_levels
from vibe_cp2k.workflow_results import datasets

LOG = """ CP2K| version string: CP2K version 2026
 GLOBAL| Run type ENERGY_FORCE
 CELL| Periodicity NONE
 MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM
 1 1 He 2 0.1 0.2 0.3 2
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2.5
 FORCES| Atomic forces [hartree/bohr]
 FORCES| 1 0.125 0 -0.5 0.515
 PROGRAM ENDED AT noon
"""


class Archive(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.log = self.root / "calculation.out"
        self.log.write_text(LOG)
        self.dest = self.root / "calculation.qvf"

    def test_isolated_converter(self):
        subprocess.run(
            [sys.executable, "-IS", qvf_output.__file__, self.log, "-o", self.dest], check=True
        )
        with zipfile.ZipFile(self.dest) as z:
            m = json.loads(z.read("manifest.json"))
            self.assertEqual(m["energies"]["total"]["value"], -2.5)
            self.assertEqual(m["source"]["program"], "CP2K")
            for s in m["sections"]:
                for entry in s["members"].values():
                    self.assertEqual(
                        hashlib.sha256(z.read(entry["path"])).hexdigest(), entry["sha256"]
                    )
            self.assertEqual(
                struct.unpack("<3d", z.read("sections/forces/gradient.bin")), (-0.125, 0, 0.5)
            )
        with self.assertRaises(FileExistsError):
            qvf_output.single_point(self.log, self.dest)

    def test_incomplete(self):
        for log in (
            LOG + LOG,
            LOG + "[ABORT]",
            LOG + "SCF run NOT converged",
            LOG.replace("FORCES| 1", "FORCES| 2"),
            LOG.replace("PROGRAM ENDED", ""),
        ):
            self.log.write_text(log)
            with self.assertRaises(ValueError):
                qvf_output.single_point(self.log, self.dest)
            self.assertFalse(self.dest.exists())

    def test_native_feature_gate(self):
        with patch(
            "subprocess.run", return_value=SimpleNamespace(stdout="cp2kflags: omp mpi")
        ) as run:
            with self.assertRaisesRegex(ValueError, "advertise"):
                qvf_output.native("unused", self.log, self.log, self.dest)
            self.assertEqual(run.call_count, 1)

    def test_returned_outputs(self):
        names = ["results.json", "results.qvf", *pipeline.SECONDARY]
        done = {}
        for name in names:
            f = self.root / name
            f.write_bytes(name.encode())
            done[name] = qvf_output.digest(f)
        pipeline.verify_outputs(self.root, done, "Input advisor")
        for changed in [dict(done, **{"../escape": ""}), {"results.json": ""}]:
            with self.assertRaises(ValueError):
                pipeline.verify_outputs(self.root, changed, "Input advisor")
        with self.assertRaises(ValueError):
            pipeline.verify_outputs(self.root, done, "Coupled dynamics")
        (self.root / "fields.qvf").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "fields.qvf"):
            pipeline.verify_outputs(self.root, done, "Input advisor")

    def test_companions(self):
        out = self.root / "water.out"
        out.write_bytes(b"log")
        for ext in (".json", ".engrad", ".gbw"):
            out.with_suffix(ext).write_text("data")
        self.assertEqual(len(list(pipeline.orca_companions(out))), 3)
        out.with_suffix(".gbw").unlink()
        self.assertEqual(len(list(pipeline.orca_companions(out))), 2)
        out.with_suffix(".engrad").unlink()
        with self.assertRaises(ValueError):
            list(pipeline.orca_companions(out))
        out.with_suffix(".engrad").symlink_to(out)
        with self.assertRaises(ValueError):
            list(pipeline.orca_companions(out))

    def test_resume(self):
        values = self.root / "values"
        values.write_text("\n".join(map(str, range(40))))
        entry = {
            "protocol": "Statistical uncertainty",
            "values": {"file": "values", "block": 2, "samples": 30},
        }
        self.log.write_text(
            json.dumps({"steps": [dict(entry, id="A"), dict(entry, id="B", needs=["A"])]})
        )
        args = self.log, self.root / "experiment", None, 0, 1
        report = pipeline.execute(*args)
        self.assertEqual(report["steps"], ["A", "B"])
        with patch.object(pipeline, "run", side_effect=AssertionError):
            self.assertEqual(report, pipeline.execute(*args, resume=True))
        (self.root / "experiment/A/results.qvf").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Changed output"):
            pipeline.execute(*args, resume=True)
        values.write_text("0")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            pipeline.execute(*args, resume=True)

    def test_dependencies(self):
        entry = {"id": "job", "protocol": "Raman", "values": {"xyz": "@previous/candidate.xyz"}}
        with self.assertRaises(ValueError):
            list(pipeline.steps({"steps": [entry]}))
        with self.assertRaises(ValueError):
            list(pipeline.steps({"steps": [dict(entry, id="../invalid")]}))

    def test_step_recovery(self):
        a = np.arange(6.0).reshape(2, 3)
        p = self.root / "frames.sqlite"
        journal = Journal(p, "key")
        journal.append(0, 0, -1.0, 0.1, a, a + 1, a - 1, np.eye(3), [], 2)
        journal.db.close()
        journal = Journal(p, "key")
        self.addCleanup(journal.db.close)
        step, x, v, f, cell, calls = journal.latest(2)
        self.assertEqual((step, calls), (0, 2))
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(v, a + 1)
        np.testing.assert_array_equal(f, a - 1)
        np.testing.assert_array_equal(cell, np.eye(3))

    def test_progress(self):
        self.assertEqual(next_point("cutoff", ["100", "120"]), "140")
        self.assertEqual(next_point("kmesh", ["1 2 1", "3 4 1"]), "5 6 1")
        self.assertAlmostEqual(float(next_point("eps", [".01", ".001"])), 1.0e-4)
        self.assertEqual(
            measurement("MO| Band gap: 1 a.u. 27 eV\nMO| Band gap: 2 a.u. 54 eV", "Gap", 1), 54.0
        )
        np.testing.assert_allclose(measurement(LOG, "Forces", 1), [[0.125, 0, -0.5]])

    def test_spectral_controls(self):
        np.testing.assert_allclose(projection("0 2 0"), [[0, 1, 0]])
        with self.assertRaises(ValueError):
            projection("0 0 0")
        s = Structure([Atom("H", np.array([0, 0, i])) for i in range(14)])
        self.assertEqual(json.loads(contacts(s))[2], [5, 6])
        self.assertEqual(len(datasets({"a": np.zeros((2, 200))})), 65)
        self.log.write_text("[find] converged after 5 SCF iterations!\n[find] Efermi : 0.1\n")
        self.assertAlmostEqual(next(fermi_levels(self.log)), 2.7211386, places=5)

    def test_spin_covariance(self):
        d = np.zeros((2, 1, 1))
        d[0, 0, 0] = 1.0
        stats = pair_statistics(d, np.zeros((3, 1, 1, 1, 1)))
        self.assertEqual(stats["slot_spin_z"], [0.5])
        self.assertEqual(stats["slot_spin_covariance"], [[0.0]])

    def test_thermostats(self):
        o = SimpleNamespace(ensemble="NVT", thermostat="GLE", tau=50.0, gle_matrix="1 0\n0 1")
        self.assertIn("REGION MASSIVE", bath(o))
        o.gle_matrix = "1 0\n0 -1"
        with self.assertRaises(ValueError):
            bath(o)
