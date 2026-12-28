"""Small structures and malformed records for the guided run types."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from water_case import water

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.run_results import coordinates, counterpoise, transport


def chain(n, periodic=True):
    atoms = [Atom("H", np.array([0.0, 0.0, 1.5 * i])) for i in range(n)]
    return (
        Structure(atoms, (True,) * 3, np.diag([6.0, 6.0, 1.5 * n]))
        if periodic
        else Structure(atoms)
    )


class GuidedRuns(unittest.TestCase):
    def test_fragment_states(self):
        options = {"run": "BSSE", "bsse_groups": "[[1,2],[3,4]]"}
        text = build(chain(4, False), options)
        self.assertEqual(text.count("&CONFIGURATION"), 5)
        self.assertIn("GHOST", text)
        for override in [
            {"bsse_groups": "[[1,2],[2,3]]"},
            {"bsse_states": "[[0,2],[0,2]]"},
            {"bsse_states": "[[1,2],[0,1]]"},
        ]:
            with self.assertRaises(ValueError):
                build(chain(4, False), options | override)
        with self.assertRaises(ValueError):
            counterpoise("CP-corrected Total energy: nan")

    def test_sampling(self):
        ar = Structure(
            [Atom("Ar", np.array([i * 3.77 + 2, 2.0, 2.0])) for i in range(3)],
            (True,) * 3,
            np.eye(3) * 24,
        )
        lj = {"method": "FIST", "potential": "Lennard-Jones", "lj": "Ar 119.8 3.405 0"}
        self.assertIn("PMHMC 1", build(ar, lj | {"run": "MC"}))
        opts = lj | {"run": "TMC"}
        with self.assertRaises(ValueError):
            build(ar, opts, ranks=1)
        with self.assertRaises(ValueError):
            build(ar, opts | {"walltime": "00:00:20"}, ranks=4)
        tmc = build(ar, opts, ranks=4)
        self.assertIn("WALLTIME 3600", tmc)
        self.assertIn("PROGRAM TMC", tmc)
        self.assertIn("TAMCSTEPS", build(water(), {"run": "TAMC"}))
        with self.assertRaises(ValueError):
            build(water(), {"run": "TAMC", "tamc_pair": "1 1"})

    def test_mc_alignment(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.xyz"
            path.write_text("1\ni = 1,E = -2\nAr 0 0 0\n")
            for row in ("", "2 -2", "1 -1", "1 -2\n2 -2"):
                path.with_suffix(".ener").write_text("# header\n" + row)
                with self.assertRaises(ValueError):
                    list(coordinates(path, ["Ar"], True))
            path.with_suffix(".ener").write_text("# header\n1 -2\n")
            (sample,) = coordinates(path, ["Ar"], True)
            self.assertEqual(sample[:2], (1, -2))
            path.write_text("1\nINITIAL BOX 1\nAR 0 0 0\n1\nFINAL BOX 1\nAR 0 0 0\n")
            path.with_name("mc_energies").write_text("Initial Energies: -2\nFinal Energies: -2\n")
            (sample,) = coordinates(path, ["Ar"], False)
            self.assertEqual(sample[:2], (0, -2))
            with self.assertRaisesRegex(ValueError, "atom order"):
                list(coordinates(path, ["Ne"], False))

    def test_propagation_and_partner(self):
        text = build(water(), {"run": "EHRENFEST_DYN", "ehrenfest_pulse": "Z"})
        self.assertIn("DELTA_PULSE_DIRECTION 0 0 1", text)
        self.assertIn("RUN_TYPE MIMIC", build(water(), {"run": "MIMIC", "poisson": "MT"}))
        with self.assertRaises(ValueError):
            build(chain(4), {"run": "MIMIC"})

    def test_two_contacts(self):
        groups = [list(range(i * 4 + 1, i * 4 + 5)) for i in range(7)]
        opts = {"run": "NEGF", "transport_layers": json.dumps(groups)}
        text = build(chain(28), opts)
        self.assertEqual(text.count("&CONTACT"), 2)
        self.assertIn("ADDED_MOS -1", text)
        with self.assertRaises(ValueError):
            build(chain(28), opts | {"transport_ranks": 2}, ranks=3)
        groups[0].reverse()
        with self.assertRaisesRegex(ValueError, "rigid translations"):
            build(chain(28), opts | {"transport_layers": json.dumps(groups)})

    def test_transport_tables(self):
        log = "NEGF run converged\nNEGF| Electric current (A) 1.0e-8\n"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "test-transm-1.trans").write_text("0 1\n1 2\n")
            dos = folder / "test-device-1.dos"
            dos.write_text("0 2\n2 3\n")
            with self.assertRaisesRegex(ValueError, "grids"):
                transport(folder, "test", log)
            dos.write_text("0 2\n1 3\n")
            self.assertEqual(transport(folder, "test", log)["grid_eV"], [0, 1])
            with self.assertRaises(ValueError):
                transport(folder, "test", log.split("\n", 1)[1])
