"""Small synthetic fixtures for the opt-in HPC regressions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from long_qmmm import reference, water_distances
from mpi_scaling import summarize


class Scaling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.series = []
        for n in (1, 2):
            samples = []
            for t in (8, 10, 20):
                folder = self.root / f"{n}-{t}"
                folder.mkdir()
                samples.append(folder.name)
                (folder / "calculation.inp").write_text("same")
                (folder / "calculation.out").write_text(
                    f"GLOBAL| Total number of message passing processes   {n}\n"
                    "GLOBAL| Number of threads for this process   1\n"
                    " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -12\n"
                    f" CP2K    1  1.0   0.01  0.01  1.0  {t / n}\n PROGRAM ENDED AT noon\n"
                )
            self.series.append({"ranks": n, "gpus": 1, "samples": samples})

    def test_scaling(self):
        _, row = summarize(self.series, self.root)["results"]
        self.assertEqual(row["median_s"], 5)
        self.assertEqual(row["mad_s"], 1)
        self.assertEqual(row["speedup"], 2)
        self.assertEqual(row["mpi_efficiency"], 1)

    def test_invalid_series(self):
        for series in (
            self.series[1:],
            self.series + self.series,
            [self.series[0], dict(self.series[1], ranks=4)],
            [self.series[0], dict(self.series[1], samples=["2-8"])],
        ):
            with self.assertRaises(ValueError):
                summarize(series, self.root)
        (self.root / "2-8" / "calculation.inp").write_text("different")
        with self.assertRaisesRegex(ValueError, "identical"):
            summarize(self.series, self.root)

    def test_failed_logs(self):
        log = self.root / "1-10" / "calculation.out"
        text = log.read_text()
        for bad in (
            text.replace("ENDED", "ABORTED"),
            text + "SCF run NOT converged",
            text.replace("10.0", "nan"),
            text.replace("process   1", "process   2"),
        ):
            log.write_text(bad)
            with self.assertRaises(ValueError):
                summarize(self.series, self.root)

    def test_geometry_across_boundary(self):
        x = np.ones((1, 380, 3)) * 4
        x[0, 0:3] = [[0, 0, 0], [0, 1, 0], [14.6404, 0, 0]]
        box = np.eye(3)[None] * 15.6404
        self.assertAlmostEqual(water_distances(x, box)[0], 1)
        with self.assertRaisesRegex(ValueError, "dissociation"):
            water_distances(x, np.eye(3)[None] * 96, periodic=False)
        x[0, 2] = [-1, 0, 0]
        self.assertAlmostEqual(water_distances(x, np.eye(3)[None] * 96, periodic=False)[0], 1)
        x[0, 21] = [-1.2, 0, 0]
        with self.assertRaisesRegex(ValueError, "contact"):
            water_distances(x, box)

    def test_reference(self):
        common = (
            "METHOD QMMM\nENSEMBLE NVT\nTYPE CSVR\nTEMPERATURE [K] 300\nMM_INDEX 1\n"
            "MM_INDEX 2 3\nTIMESTEP [fs] 0.5\nSTEPS 70000\nEPS_SCF 1e-07\n&QS\nMETHOD "
        )
        for model, details in {
            "DFTB": "SELF_CONSISTENT T\nECOUPL GAUSS",
            "PM6": "ANALYTICAL_GRADIENTS T\nECOUPL COULOMB\nEPSILON [K_e] 42.0921407225\nSIGMA [angstrom] 1.77529387564",
            "GPW": "&XC_FUNCTIONAL PBE\nCUTOFF 300\nNGRIDS 2\nCENTER_GRID T\nNOCOMPATIBILITY\n&PERIODIC\nGMAX 1.0\nECOUPL GAUSS\nEXTRAPOLATION ASPC\nEXTRAPOLATION_ORDER 3",
        }.items():
            deck = common + model + "\n" + details
            if model == "GPW":
                deck = deck.replace("1e-07", "1e-08")
            self.assertEqual(reference(deck), model)
            short = deck.replace("STEPS 70000", "STEPS 10")
            self.assertEqual(reference(short, smoke=True), model)
            with self.assertRaisesRegex(ValueError, "STEPS"):
                reference(short)
            with self.assertRaisesRegex(ValueError, "ECOUPL"):
                reference(deck.replace("ECOUPL", "OTHER"))
