"""Restart streams, solvated cells and solver choices without a CP2K installation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vibe_cp2k.active import block, dimensions, space_plan, worker_command
from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.fields import AUTO_CI, FIELDS
from vibe_cp2k.generator import build, options
from vibe_cp2k.inputs import _index
from vibe_cp2k.mdstats import audit_energy
from vibe_cp2k.methods import sirius


class Production(unittest.TestCase):
    def test_equilibration_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "first.ener", Path(tmp) / "second.ener"
            a.write_text("# header\n0 0 1 800 -1 0 0\n2 1 1 290 -2 0.001 0.2\n")
            b.write_text("2 1 1 290 -2 0.001 0\n4 2 1 310 -3 0.002 0.1\n")
            summary = audit_energy([a, b], 1)
            self.assertEqual(summary["samples"], 3)
            self.assertEqual(summary["production_samples"], 2)
            self.assertEqual(summary["temperature_min_K"], 290)
            self.assertEqual(summary["temperature_max_K"], 310)
            self.assertEqual(summary["production_ps"], 0.001)
            self.assertEqual(audit_energy([a, b], 0.2, minimum_ps=0.001), summary)
            for duration in (0, -0.5, 0.002, float("inf"), float("nan")):
                with self.subTest(duration=duration), self.assertRaises(ValueError):
                    audit_energy([a, b], 1, minimum_ps=duration)
            self.assertEqual(summary["repeated_boundaries"], 1)
            self.assertEqual(summary["temperature_mean_K"], 300.0)
            self.assertAlmostEqual(summary["conserved_drift_Ha_per_ps"], 1.0)
            with self.assertRaises(ValueError):
                audit_energy([a, b], 2)
            for record in (
                "",
                "2 1 1 310 -2 0.001 0",
                "6 3 1 310 -2 0 0",
                "4 1 1 320 -2 0 0",
                "4 2 1 nan 0 0 0",
                "4 2 1 300 0",
            ):
                with self.subTest(record=record), self.assertRaises(ValueError):
                    b.write_text(record)
                    audit_energy([a, b])

    def test_automatic_solver_is_concrete(self):
        for n, solver in ((2, "vibe-qc CASCI"), (8, "PySCF FCI")):
            o = options(
                {
                    "active": AUTO_CI,
                    "run": "ENERGY",
                    "as_electrons": n,
                    "as_indices": " ".join(map(str, range(1, n + 1))),
                }
            )
            with patch("vibe_cp2k.schema.catalog", return_value={"paths": {}}):
                text = block(o, n, "NONE", 1, n)
            self.assertIn(f"# vibe-cp2k solver = {solver}\n", text)
            self.assertIn("bytes per real vector", text)
        self.assertEqual(space_plan(10, 10)["determinants"], 63504)
        self.assertEqual(space_plan(10, 10)["ci_vector_bytes"], 508032)
        self.assertEqual(space_plan(7, 7, 2)["determinants"], 1225)
        self.assertEqual(space_plan(32, 1, 2)["solver"], "PySCF FCI")
        with self.assertRaisesRegex(ValueError, "2500"):
            dimensions(8, 8)
        with self.assertRaises(ValueError):
            space_plan(8, 7)

    def test_block2_socket(self):
        structure = Structure([Atom("H", np.array([0.0, 0.0, z])) for z in range(3)])
        settings = {
            "active": "block2 DMRG",
            "electronic": "GAPW",
            "as_electrons": 3,
            "as_indices": "1 2 3 4",
            "dmrg_bond": 512,
            "dmrg_sweeps": 20,
            "dmrg_weight": "1e-6",
            "dmrg_tol": 1e-9,
            "dmrg_symmetry": "SZ",
        }
        with tempfile.TemporaryDirectory() as tmp:
            restart = Path(tmp) / "old state.mps"
            restart.touch()
            settings["dmrg_restart"] = str(restart)
            # Input generation needs only alias records, even before CP2K is installed.
            data = Path(tmp)
            (data / "BASIS_SET").write_text("H DZVP-ALL\n")
            (data / "POTENTIAL").write_text("H ALL\n")
            with (
                patch("vibe_cp2k.quickstep.DATA", data),
                patch("vibe_cp2k.quickstep._index", side_effect=lambda name: _index(data / name)),
                patch("vibe_cp2k.schema.catalog", return_value={"paths": {}}),
            ):
                text = build(structure, settings, mult=2)
                roks = build(structure, dict(settings, as_selection="Canonical ROKS"), mult=2)
            self.assertIn("UKS T", text)
            self.assertIn("ROKS T", roks)
            self.assertIn("ORBITAL_SELECTION CANONICAL", roks)
            self.assertNotIn("ACTIVE_ORBITAL_INDICES", roks)
            for inp in [text, roks]:
                cmd = list(map(str, worker_command("block2 DMRG", inp)))
                self.assertIn("client-dmrg.py", [Path(arg).name for arg in cmd])
                self.assertIn("--uhf", cmd)
                for key, value in {
                    "--backend": "block2",
                    "--symmetry": "sz",
                    "--bond-dimension": "512",
                    "--sweeps": "20",
                    "--energy-tol": "1e-09",
                    "--max-discarded-weight": "1e-06",
                    "--checkpoint": "dmrg.mps",
                    "--restart": str(restart),
                }.items():
                    self.assertEqual(cmd[cmd.index(key) + 1], value)
        with self.assertRaisesRegex(ValueError, "at least three"):
            dimensions(2, 2, "block2 DMRG")
        self.assertEqual(dimensions(64, 2, "block2 DMRG"), 64**2)

    def test_electrolyte(self):
        atoms = [
            Atom(s, np.asarray(p, float))
            for s, p in (
                ("O", (1, 1, 1)),
                ("H", (1.96, 1, 1)),
                ("H", (0.76, 1.93, 1)),
                ("Na", (4, 3, 3)),
                ("Cl", (8, 8, 8)),
            )
        ]
        cell = Structure(atoms, (True,) * 3, np.eye(3) * 16)
        settings = {"method": "FIST", "potential": "NaCl · flexible TIP3P", "run": "ENERGY_FORCE"}
        inp = build(cell, settings)
        md = dict(
            settings,
            run="MD",
            ensemble="NPT_I",
            steps=100,
            md_stride=20,
            force_history="On",
            vel_history="On",
        )
        self.assertEqual(build(cell, md).count("MD 20\n"), 5)
        with self.assertRaisesRegex(ValueError, "divides"):
            build(cell, dict(md, steps=103))
        model = dict(
            md,
            method="QMMM",
            ensemble="NVT",
            electronic="DFTB",
            qm_atoms="1-3",
            qm_box="7.5 7.5 7.5",
            coupling="GAUSS",
            printing="LOW",
        )
        with tempfile.TemporaryDirectory() as tmp, patch("vibe_cp2k.quickstep.DATA", Path(tmp)):
            params = Path(tmp) / "DFTB/scc"
            params.mkdir(parents=True)
            (params / "scc_parameter").write_text("O O pair\nO H pair\nH O pair\nH H pair\n")
            (params / "pair").touch()
            text = build(cell, model)
            self.assertEqual(text.count("MD 20\n"), 4)
            self.assertIn("COMMENSURATE", text)
            self.assertIn("NOCOMPATIBILITY", text)
            self.assertIn("SELF_CONSISTENT T", text)
            self.assertEqual(
                build(cell, dict(model, qm_extra="NOCOMPATIBILITY")).count("NOCOMPATIBILITY"), 1
            )
            with self.assertRaisesRegex(ValueError, "divides"):
                build(cell, dict(model, steps=105))
            with self.assertRaisesRegex(ValueError, "no GAUSS"):
                build(cell, dict(model, electronic="PM6"))
            # Input generation only needs basis and pseudopotential alias records.
            basis = Path(tmp) / "basis"
            pseudo = Path(tmp) / "pseudo"
            basis.write_text(
                "H DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q1\n"
                "O DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q6\n"
            )
            pseudo.write_text("H GTH-PBE-q1\nO GTH-PBE-q6\n")
            gpw = dict(
                model, electronic="GPW", qm_gmax=1.0, basis_file=str(basis), pseudo_file=str(pseudo)
            )
            embedded = build(cell, gpw)
            self.assertIn("&PERIODIC\n      GMAX 1.0", embedded)
            self.assertNotIn("CENTER_GRID", embedded)
            centered = dict(gpw, qm_center_grid="On")
            self.assertIn("CENTER_GRID T", build(cell, centered))
            with self.assertRaisesRegex(ValueError, "centering"):
                build(cell, dict(centered, qm_extra="CENTER SETUP_ONLY"))
            self.assertEqual(embedded.count("NOCOMPATIBILITY"), 1)
            self.assertNotIn("&PERIODIC", build(cell, dict(gpw, qm_gmax=0)))
            self.assertNotIn("&PERIODIC", build(cell, dict(gpw, coupling="NONE")))
            with self.assertRaisesRegex(ValueError, "only once"):
                build(cell, dict(gpw, qm_extra="&PERIODIC\n&END PERIODIC"))
            with self.assertRaisesRegex(ValueError, "numerical range"):
                build(cell, dict(gpw, qm_gmax=-1))
        with patch("vibe_cp2k.quickstep.check_se"):
            pm6 = dict(model, electronic="PM6", coupling="COULOMB")
            with self.assertRaisesRegex(ValueError, "NaCl · CHARMM TIP3P"):
                build(cell, pm6)
            text = build(cell, dict(pm6, potential="NaCl · CHARMM TIP3P"))
            self.assertIn("METHOD PM6", text)
            self.assertIn("Check conserved-quantity drift", text)
            self.assertIn("ECOUPL COULOMB", text)
            self.assertIn("K [kcalmol*angstrom^-2] 450", text)
            self.assertIn("K [kcalmol*rad^-2] 55", text)
            self.assertEqual(text.count("&LENNARD-JONES"), 10)
            self.assertNotIn("EPSILON [K_e] 0\n", text)
            self.assertIn("EPSILON [K_e] 42.0921407225", text)
            self.assertIn("SIGMA [angstrom] 1.77529387564", text)
            self.assertIn("CHARGE -0.834", text)
            with self.assertRaisesRegex(ValueError, "cell height"):
                build(cell, dict(pm6, potential="NaCl · CHARMM TIP3P", rcut=8))
            isolated = build(
                cell, dict(pm6, potential="NaCl · CHARMM TIP3P", boundary="NONE", rcut=40)
            )
            self.assertIn("EWALD_TYPE NONE", isolated)
            self.assertNotIn("Check conserved-quantity drift", isolated)
            self.assertNotIn("PERIODIC XYZ", isolated)
            with self.assertRaisesRegex(ValueError, "periodic cell"):
                build(cell, dict(settings, boundary="NONE"))
            pure = Structure(
                atoms[:3] + [Atom(a.symbol, a.position + 4) for a in atoms[:3]],
                cell.pbc,
                cell.lattice_vectors,
            )
            with self.assertRaisesRegex(ValueError, "Water · CHARMM TIP3P"):
                build(pure, dict(pm6, potential="Water · flexible"))
            clean = build(pure, dict(pm6, potential="Water · CHARMM TIP3P"))
            self.assertEqual(clean.count("&LENNARD-JONES"), 3)
            self.assertNotIn("ATOM Na", clean)
            self.assertIn("EPSILON [K_e] 42.0921407225", clean)
        self.assertIn("K [kcalmol*angstrom^-2] 553", inp)
        self.assertIn("EPSILON [K_e] 0\n", inp)
        self.assertIn("CHARGE -0.834", inp)
        self.assertIn("ATOMS Na Cl", inp)
        self.assertIn("ATOMS 1 3", inp)
        self.assertIn("EWALD_TYPE SPME", inp)
        self.assertEqual(inp.count("&LENNARD-JONES"), 10)
        with self.assertRaisesRegex(ValueError, "cell height"):
            build(cell, dict(settings, rcut=8))
        with self.assertRaisesRegex(ValueError, "equal numbers"):
            build(Structure(atoms[:-1], cell.pbc, cell.lattice_vectors), settings)

    def test_sirius_device(self):
        with (
            patch(
                "vibe_cp2k.generator.installed_fields",
                return_value=[f for f in FIELDS if f["key"] != "method"],
            ),
            patch("vibe_cp2k.methods._index", return_value={("Fe", "GTH-PBE")}),
        ):
            for device in ("CPU", "GPU"):
                o = options({"method": "SIRIUS", "pw_device": device})
                self.assertIn("PROCESSING_UNIT " + device, sirius(o, ["Fe"], "XYZ")[0])
