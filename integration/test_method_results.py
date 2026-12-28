"""Numerical identities and failure cases for the optional method workflows."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from qvf.units import HARTREE_IN_EV

from vibe_cp2k.excitations import excited
from vibe_cp2k.ipi import launch
from vibe_cp2k.levels import levels, orbital_free
from vibe_cp2k.potentials import inspect_model
from vibe_cp2k.special import gaussians, harmonic, hills, path_profile, realtime, spectrum
from vibe_cp2k.studies import assign, settings
from vibe_cp2k.subsystems import links


class MethodResults(unittest.TestCase):
    def test_spin_transport(self):
        from vibe_cp2k.run_results import transport

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            log = "NEGF run converged\nNEGF| Alpha-spin electric current (A) 1e-8\nNEGF| Beta-spin electric current (A) -2e-8\n"
            for name in ("test-transm-1.trans", "test-device-1.dos"):
                (folder / name).write_text("0 3 1 2\n1 2 1 1\n")
            data = transport(folder, "test", log)
            self.assertEqual(data["current_A"], -1e-8)
            self.assertEqual(data["spin_transmission_G0"], [[1, 1], [2, 1]])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                transport(folder, "test", log.split("NEGF| Beta")[0])
            (folder / name).write_text("0 3 2 2\n1 2 1 1\n")
            with self.assertRaisesRegex(ValueError, "disagree"):
                transport(folder, "test", log)

    def test_orbital_probabilities(self):
        from vibe_cp2k.embedding import pair_statistics

        x = np.array([[[0.5]], [[0.5]]])
        for g in (np.array([[[[0.5]]]]), np.full((3, 1, 1, 1, 1), 0.25)):
            row = pair_statistics(x, g)
            np.testing.assert_allclose(row["pair_probabilities"], [[0.25] * 4])
            self.assertAlmostEqual(row["max_pair_entropy_nats"], np.log(4))
        with self.assertRaisesRegex(ValueError, "probabilities"):
            pair_statistics(x, np.full((1, 1, 1, 1), 2.0))

    def test_optical(self):
        from vibe_cp2k.excitations import optical

        log = "BSE|   1 Singlet -ABBA- 4.1\nBSE| 1 -ABBA- 0.0 0.2 0.0 0.012\n"
        data = excited(log)
        self.assertAlmostEqual(optical(data, axis="Y")["sum_f"], 0.036)
        self.assertEqual(optical(data, axis="X")["sum_f"], 0)
        s = optical(data)
        self.assertAlmostEqual(sum(s["strength_per_eV"]) * np.diff(s["energy_eV"])[0], 0.012)
        with self.assertRaises(ValueError):
            excited(log.replace("1 -ABBA-", "2 -ABBA-"))
        with self.assertRaisesRegex(ValueError, "strengths"):
            optical(excited("BSE| 1 Triplet -TDA- 2.4\n"))

    def test_spatial_orbitals(self):
        from vibe_cp2k.fields import NDDO
        from vibe_cp2k.minimal import _transform

        s = np.array([[1.0, 0.3], [0.3, 1.0]])
        c = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
        for mode in NDDO:
            w, _ = _transform(c, s, mode)
            np.testing.assert_allclose(w.T @ s @ w, np.eye(2), atol=1.0e-12)
        mapped, _ = _transform(w, s, "DFTB")
        np.testing.assert_allclose(mapped, w, atol=1.0e-12)
        with self.assertRaisesRegex(ValueError, "overlap"):
            _transform(c, s, "GFN2-xTB")
        with self.assertRaisesRegex(ValueError, "dependence"):
            _transform(c, np.ones_like(s), "PM6")

    def test_checkpoint(self):
        from vibe_cp2k.ipi import resume_xml
        from vibe_cp2k.pint import normal_modes

        xml = "<simulation><step>4</step><total_steps>4</total_steps><prng/><ffsocket mode='unix'><address>old</address></ffsocket><system><beads/></system></simulation>"
        result = resume_xml(xml, 4)
        self.assertIn("<total_steps>8</total_steps>", result)
        self.assertIn("{{SOCKET}}", result)
        for bad in [xml.replace("unix", "inet"), xml.replace("<prng/>", ""), ""]:
            with self.assertRaises(ValueError):
                resume_xml(bad, 5)
        for n in (2, 3, 4, 5):
            x = np.arange(n * 6).reshape(n, 2, 3)
            x = x - x.mean(axis=0)
            self.assertAlmostEqual((normal_modes(x)[1:] ** 2).sum(), np.mean((x**2).sum(axis=-1)))

    def test_amber_current_geometry(self):
        from importlib.util import find_spec

        if not (find_spec("openmm") and find_spec("parmed")):
            self.skipTest("Install the amber extra")
        from vibe_cp2k.amber import parameterize
        from vibe_cp2k.core import Atom, Structure
        from vibe_cp2k.generator import build

        with tempfile.TemporaryDirectory() as work:
            pdb = Path(work) / "water.pdb"
            top = Path(work) / "water.prmtop"
            pdb.write_text("""HETATM    1    O HOH A   1       0.000   0.000   0.000  1.00  0.00           O
HETATM    2   H1 HOH A   1       0.757   0.000   0.586  1.00  0.00           H
HETATM    3   H2 HOH A   1      -0.757   0.000   0.586  1.00  0.00           H
END
""")
            parameterize(pdb, top)
            opts = {"method": "FIST", "potential": "AMBER topology", "amber_path": str(top)}
            xyz = np.array([[0, 0, 0], [0.76, 0, 0.6], [-0.76, 0, 0.6]])
            mol = Structure([Atom(s, row) for s, row in zip("OHH", xyz, strict=True)])
            text = build(mol, opts)
            self.assertIn("PARMTYPE AMBER", text)
            self.assertIn("CONNECTIVITY AMBER", text)
            coords = np.array(
                [
                    row.split()[1:]
                    for row in text.split("&COORD\n")[-1]
                    .split("&END COORD")[0]
                    .strip()
                    .splitlines()
                ],
                float,
            )
            np.testing.assert_allclose(coords - coords[0], xyz)
            with self.assertRaises(ValueError):
                build(mol, opts, charge=1)
            with self.assertRaises(ValueError):
                parameterize(pdb, top)

    def test_ligand_order_and_charge(self):
        from importlib.util import find_spec

        if not (find_spec("openff") and find_spec("openff.nagl") and find_spec("rdkit")):
            self.skipTest("Install the ligand extra")
        import parmed
        from rdkit import Chem
        from rdkit.Chem import AllChem

        from vibe_cp2k.amber import parameterize

        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "ligands.sdf"
            out = source.with_suffix(".prmtop")
            source.write_text(Chem.MolToMolBlock(Chem.MolFromSmiles("CCO")) + "$$$$\n")
            with self.assertRaisesRegex(ValueError, "hydrogen"):
                parameterize(source, out)
            self.assertFalse(out.exists())
            elements = []
            with Chem.SDWriter(str(source)) as writer:
                for smiles in ("CCO", "CC(=O)[O-]"):
                    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
                    self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=121), 0)
                    elements.extend(a.GetAtomicNum() for a in mol.GetAtoms())
                    writer.write(mol)
            parameterize(source, out)
            top = parmed.amber.AmberParm(str(out))
            self.assertEqual([a.atomic_number for a in top.atoms], elements)
            self.assertEqual(len(top.bonds), len(elements) - 2)
            self.assertAlmostEqual(sum(a.charge for a in top.atoms), -1, places=6)

    def test_driver_bounds(self):
        for count, timeout in ((0, 1), (1, np.inf), (1, -1)):
            with self.assertRaises(ValueError):
                launch(None, None, None, count=count, timeout=timeout)

    def test_model_metadata(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "model.pt"
            with zipfile.ZipFile(p, "w") as archive:
                archive.writestr("model/extra/type_names", "C N O")
                archive.writestr("model/data.pkl", b"untrusted bytes")
            values = inspect_model(p)
            self.assertEqual(values["elements"], ["C", "N", "O"])
            self.assertEqual(len(values["sha256"]), 64)

    def test_boundaries(self):
        self.assertIn("QM_INDEX 2", links("3 2 1.33", {1, 2}, 4)[0])
        for bad in ("2 3 1\n3 2 1", "1 2 1", "2 5 1", "3 4 1", "1 3 nan"):
            with self.assertRaises(ValueError):
                links(bad, {1, 2}, 4)

    def test_ofgpw(self):
        self.assertEqual(orbital_free("Total energy: -1"), {})
        self.assertEqual(
            orbital_free("*** SCF run converged in 3 steps ***\nTotal energy: -1")["total_Ha"], -1
        )
        self.assertNotIn("mayer_1based", levels("MULLIKEN POPULATION ANALYSIS\n# Total charge"))

    def test_gw_tables(self):
        table = "Sigx-vxc\n 1 ( occ ) -1.02 -0.5 0.1 -1.42\n 2 ( vir ) 0.2 -0.5 1.1 0.8\n"
        start = "G0W0 results\n" + table + "G0W0 HOMO-LUMO gap (eV) 2.22\n"
        cycle = (
            "Eigenvalue-selfconsistency cycle: 2\n"
            + table
            + "HOMO-LUMO gap in evGW iteration 2 (eV) 2.22\n"
        )
        self.assertEqual(len(excited(start + cycle)["evgw_history"]), 2)
        self.assertNotIn("gw_gap_eV", excited(start + start))
        with self.assertRaises(ValueError):
            excited(start + cycle.replace("iteration 2", "iteration 3"))
        with self.assertRaises(ValueError):
            excited(start + cycle.replace("2 ( vir )", "3 ( vir )"))

    def test_convergence_metadata(self):
        text = "BASIS_SET A\nCUTOFF 120\nRPA_NUM_QUAD_POINTS 24"
        key = "static_input_sha256"
        self.assertEqual(settings(text)[key], settings(text.replace("24", "32"))[key])
        self.assertNotEqual(settings(text)[key], settings(text.replace(" A", " B"))[key])
        self.assertFalse(settings(text + "\nCUTOFF 400"))

    def test_root_crossing(self):
        eye = np.eye(2)
        np.testing.assert_array_equal(assign(eye, eye[::-1], 0.9)[0], [1, 0])
        for bad in (-eye, np.ones((2, 2)) * 0.707):
            with self.assertRaises(ValueError):
                assign(eye, bad, 0.5)

    def test_minimum_image_band(self):
        xyz = np.zeros((3, 1, 3))
        xyz[:, 0, 0] = [9, 0, 1]
        box = np.repeat((np.eye(3) * 10)[None], 3, axis=0)
        data = path_profile(xyz, [1, 1.3, 1.1], box, [True] * 3)
        np.testing.assert_allclose(data["path_A"], [0, 1, 2])
        self.assertAlmostEqual(data["reverse_eV"], 0.2 * HARTREE_IN_EV)
        self.assertNotIn("forward_eV", path_profile(xyz, [1, 2, 3], box, [True] * 3))

    def test_vibrations(self):
        with self.assertRaises(ValueError):
            harmonic([-80, 0, 1200], 300)
        r = harmonic([-80, 0, 1200], 300, True)
        self.assertEqual(r["excluded_cm_1"], [-80, 0])
        self.assertAlmostEqual(r["F_vib_kJ_mol"] + 0.3 * r["S_vib_J_mol_K"], r["U_vib_kJ_mol"])
        self.assertAlmostEqual(harmonic([1000], 1)["ZPE_kJ_mol"], 5.98133, 4)

    def test_hills(self):
        np.testing.assert_allclose(gaussians([0, 2], [0], [2], [3]), [3, 3 * np.exp(-0.5)])
        with self.assertRaises(ValueError):
            gaussians([0], [0], [0], [2])
        with self.assertRaises(ValueError):
            hills("&METADYN\nWELL_TEMPERED T\n&END METADYN")

    def test_pulse(self):
        samples = np.arange(128)
        x = np.zeros((128, 3))
        x[:, 0] = 2 + np.sin(2 * np.pi * 7 * samples / len(samples))
        r = spectrum(x, 0.1)
        self.assertEqual(np.argmax(np.array(r["dipole_power_D2"])[:, 0]), 7)
        with self.assertRaises(ValueError):
            realtime("STEPS 5\nTIMESTEP [au_t] 1", "Real time propagation step: 2")
