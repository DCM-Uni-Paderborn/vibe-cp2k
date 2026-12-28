import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.field_panel import review
from vibe_cp2k.generator import build
from vibe_cp2k.sketch import periodic
from vibe_cp2k.spectra import mesh_dos, path_sets


class MeshFields(unittest.TestCase):
    def libraries(self):
        # The core suite runs before CP2K is installed. Only headers are
        # needed for matching aliases and valences during input generation.
        directory = Path(self.enterContext(TemporaryDirectory()))
        basis = directory / "basis"
        potential = directory / "potential"
        elements = {"Mg": 10, "O": 6, "Si": 4}
        basis.write_text(
            "".join(
                f"{e} DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q{q}\n" for e, q in elements.items()
            )
        )
        potential.write_text("".join(f"{e} GTH-PBE-q{q}\n" for e, q in elements.items()))
        return {"basis_file": str(basis), "pseudo_file": str(potential)}

    def test_preset(self):
        sites = [
            SimpleNamespace(occupancy=1, disorder_group=None, symbol=name, fractional=[x] * 3)
            for name, x in (("Mg", 0), ("O", 0.5))
        ]
        solid = SimpleNamespace(
            sites=sites,
            charge=0,
            multiplicity=1,
            provenance={"builder": {"prototype": "rocksalt"}},
            cell_setting="primitive",
            lattice_angstrom=(np.ones((3, 3)) - np.eye(3)) * 2.1,
            pbc=(True,) * 3,
        )
        spec = SimpleNamespace(
            cp2k={
                **self.libraries(),
                "run": "CELL_OPT",
                "pressure_gpa": "-2.5",
                "wavefunction": "Off",
            }
        )
        text = periodic(solid, spec, 5, False)["text"]
        self.assertIn("EXTERNAL_PRESSURE [GPa] -2.5", text)
        self.assertIn("MONKHORST-PACK 2 2 2", text)
        spec.cp2k["kmesh"] = "1 1 1"
        self.assertIn("MONKHORST-PACK 1 1 1", periodic(solid, spec, 5, False)["text"])
        spec.cp2k["pressure_gpa"] = "nan"
        with self.assertRaises(ValueError):
            periodic(solid, spec, 5, False)

    def test_bands(self):
        path = "Γ 0 0 0\nX 0.5 0 0\n\nY 0 0.5 0\nΓ 0 0 0"
        self.assertEqual(len(list(path_sets(path, (True, True, False), 3))), 2)
        with self.assertRaises(ValueError):
            list(path_sets(path, (True, False, False), 3))
        with self.assertRaises(ValueError):
            list(path_sets(path + "\n\nZ 0 0 1", (True,) * 3, 3))
        crystal = Structure([Atom("Si", np.zeros(3))], (True,) * 3, np.eye(3) * 5)
        text = build(
            crystal,
            {**self.libraries(), "band_path": path, "kmesh": "2 2 2", "wavefunction": "Off"},
        )
        self.assertEqual(text.count("&KPOINT_SET"), 2)

    def test_spin_curves(self):
        header = "# {} at iteration step i = 0\n# E(Fermi) = {} eV\n# X\n# Energy zero: ABSOLUTE\n# Gaussian broadening, FWHM = 0.1 eV\n# Energy[eV] "
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "a-curve-1.dos").write_text(
                header.format("DOS", "1 2")
                + "Alpha_Density Occupation Beta_Density Occupation\n1 2 1 1 1\n2 3 0 0 0\n"
            )
            for name, level, values in [
                ("ALPHA", 1, "1 2 2\n2 3 3\n"),
                ("BETA", 2, "1 1 1\n2 0 0\n"),
            ]:
                p = folder / f"a-{name}_k1_curve-1.pdos"
                p.write_text(
                    header.format("K-point projected DOS for atomic kind H", level)
                    + "total s\n"
                    + values
                )
            builder = Mock()
            self.assertEqual(mesh_dos(builder, folder, "a", {}), (2, 2))
            self.assertEqual(builder.add_binary.call_args.args[3].shape, (2, 1, 2))
            p.write_text(p.read_text().replace("2 0 0", "3 0 0"))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                mesh_dos(builder, folder, "a", {})

    def test_review(self):
        state = SimpleNamespace(
            section_list=[{"id": "s", "kind": "structure"}, {"id": "t", "kind": "trajectory"}],
            selected_section="t",
            trajectory_frame=2,
            is_periodic=False,
        )
        engines = ["vibe-qc", "CP2K", "ORCA"]
        for engine in engines:
            state.calc_engine = engine
            ready, summary = review(state, engines)
            self.assertTrue(ready)
            self.assertIn("frame 3", summary)
            self.assertFalse(review(state, [])[0])
        state.is_periodic = True
        self.assertFalse(review(state, engines)[0])
        state.calc_engine = "CP2K"
        state.trajectory_playing = True
        self.assertFalse(review(state, engines)[0])
