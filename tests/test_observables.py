"""Numerical invariants, units and selection for CP2K observables."""

import unittest

import numpy as np

from vibe_cp2k.embedding import validate_state
from vibe_cp2k.excitations import excited
from vibe_cp2k.observables import force_metrics, lines


class Analysis(unittest.TestCase):
    def test_force_regions(self):
        f = np.array([[0, 0, 3], [0, -4, 0], [0, 0, 0]], float)
        m = force_metrics(f, {"all": [0, 1, 2], "qm": [0, 2], "mm": [1]})
        self.assertAlmostEqual(m["all_rms_Ha_per_bohr"], 5 / np.sqrt(3))
        self.assertEqual(m["mm_max_atom_1based"], 2)
        self.assertEqual(m["qm_max_Ha_per_bohr"], 3)
        f[1, 2] = np.nan
        with self.assertRaises(ValueError):
            force_metrics(f, {"all": [0, 1, 2]})

    def test_inspect_frame(self):
        r = {"step": [1, 2], "gyration_A": [[1.0, 2.0], [3.0, 4.0]], "qm_atoms_1based": [1, 2, 3]}
        text = lines(r, 1)
        self.assertIn("[3.0, 4.0]", text)
        self.assertIn("[1, 2, 3]", text)
        with self.assertRaises(ValueError):
            lines(r, 2)

    def test_excitation(self):
        log = """Transition dipole (a.u.)
 TDDFPT| 1 4.2 0.3 -2.0E-04 0.05 0.1
 TDDFPT| 2 5.2 0.0 0.0 0.1 0.2
 Excitation analysis
 1 4.2 eV
     3 5 -0.75
 2 5.2 eV
     4 5 0.80
 ----
 """
        states = excited(log)["excitations"]
        self.assertEqual(states[0]["dipole_au"], [0.3, -0.0002, 0.05])
        self.assertEqual(states[0]["transitions"][0]["amplitude"], -0.75)
        self.assertEqual(states[1]["transitions"][0]["occupied"], 4)
        self.assertIn("4 → 5", lines({"excitations": states}))

    def test_quasiparticles(self):
        text = """G0W0 results
 Molecular orbital   E_SCF (eV) Sigc (eV) Sigx-vxc (eV) E_GW (eV)
 4 ( occ )  -8.0  0.1 -0.3 -8.2
 5 ( vir )  1.0   0.2  0.5  1.7
 G0W0 HOMO-LUMO gap (eV)  9.9
 """
        report = excited(text)
        self.assertEqual(report["gw_gap_eV"], 9.9)
        self.assertEqual(report["gw_levels"][1]["gw_eV"], 1.7)
        self.assertNotIn("gw_gap_eV", excited(text * 2))
        self.assertNotIn("gw_gap_eV", excited(text.split("HOMO")[0]))

    def test_ri_energies(self):
        log = (
            " MP2 Energy SO component (singlet) = -0.1\n Second order perturbation energy = -0.15\n"
        )
        self.assertEqual(excited(log)["mp2_correlation_Ha"], -0.15)
        self.assertEqual(
            excited(" RI-RPA energy  = -0.25\n EXX energy = -1.0\n"),
            {
                "rpa_correlation_Ha": -0.25,
                "exact_exchange_Ha": -1.0,
                "exx_plus_rpa_correlation_Ha": -1.25,
            },
        )
        self.assertEqual(excited(" Total RI-RPA Time= 1.2\n"), {})

    def test_solver_validation(self):
        state = {
            "rdm1": np.array([[2.0]]),
            "rdm2": np.full((1,) * 4, 2.0),
            "rdm1s": np.ones((2, 1, 1)),
            "h1": np.array([[-1.0]]),
            "eri": np.full((1,) * 4, 0.5),
            "inactive": np.array(0.1),
            "energy": np.array(-1.5),
            "spin_square": np.array(0.0),
            "projected_residual": np.array(0.0),
            "determinants": np.array(1),
        }
        inp = "ACTIVE_ELECTRONS 2\nACTIVE_ORBITALS 1"
        log = "ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -1.4\nPROGRAM ENDED AT"
        self.assertAlmostEqual(validate_state(state, inp, log)["energy"], -1.4)
        for key in ("rdm2", "rdm1s", "eri", "energy", "inactive"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_state(state | {key: state[key] + 0.1}, inp, log)
        with self.assertRaises(ValueError):
            validate_state(state, inp, log + "[ABORT]")
        with self.assertRaises(ValueError):
            validate_state(state, inp.replace("ELECTRONS 2", "ELECTRONS 1"), log)
