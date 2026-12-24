"""Calculation fields, method-specific settings and engine discovery in the local viewer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_editor import EXAMPLES
from vibeviewer.app.helpers import _build_section_list
from vibeviewer.input_generator import generate_input_script, selected_functional
from vibeviewer.qvf import QVFReader

from vibe_cp2k import field_panel, volumes


class FieldPanel(unittest.TestCase):
    def test_existing_results(self):
        for name, grids, waves in [
            ("water-rhf", 0, 4),
            ("water-fields", 3, 0),
            ("water-orbitals", 2, 0),
            ("water-pbe", 0, 0),
        ]:
            with self.subTest(name=name), QVFReader(EXAMPLES / (name + ".qvf")) as reader:
                rows = _build_section_list(reader)
                self.assertEqual(sum(r.get("field_group") == "grids" for r in rows), grids)
                self.assertEqual(sum(r.get("field_group") == "waves" for r in rows), waves)
                titles = {r["field_title"] for r in rows if r.get("field_group")}
                self.assertEqual(len(titles), grids + waves)
                if waves:
                    self.assertIn("Localized Orbitals (IBO)", titles)
                if grids == 3:
                    self.assertTrue(any("V_HARTREE" in title for title in titles))

    def test_invalid_or_incomplete(self):
        row = {"kind": "volume.generic", "supported": True, "status": "ok", "partial": False}
        self.assertEqual(field_panel.field_group(row), "grids")
        for changed in [{"status": "error"}, {"supported": False}, {"partial": True}]:
            self.assertIsNone(field_panel.field_group(row | changed))

    def test_document_switch(self):
        state = SimpleNamespace(
            orca_plot_subtract="prior",
            scalar_cube_path="old.cube",
            scalar_source="Cube file",
            orca_plot_densities=["other"],
        )
        field_panel.reset_document(state)
        self.assertEqual(state.scalar_source, field_panel.CURRENT)
        for key in [
            "orca_plot_subtract",
            "scalar_cube_path",
            "orca_plot_densities",
            "orca_plot_gbw",
        ]:
            self.assertFalse(getattr(state, key))

    def test_method_change(self):
        for method in ("rhf", "uhf", "ump2", "rmp2", "uks", "rks"):
            params = SimpleNamespace(calc_method=method, calc_functional="pbe")
            expected = method in ("uks", "rks")
            functional = selected_functional(params)
            self.assertEqual(functional, "pbe" if expected else "")
            script = generate_input_script(
                "single_point",
                {
                    "atoms": [{"symbol": "H", "position": [0.0, 0.0, z]} for z in (0.0, 0.74)],
                    "method": method,
                    "functional": functional,
                },
            )
            self.assertEqual("functional" in script, expected)

    def test_orbital_grid(self):
        state = SimpleNamespace(density_outputs="None", density_orbitals="HOMO + LUMO")
        viewer = SimpleNamespace(server=SimpleNamespace(state=state))
        volumes.setup_quickstep(viewer)
        self.assertEqual(state.cpgen_orbital_cubes, "HOMO + LUMO")
        state.cpgen_kmesh = "2 2 2"
        volumes.setup_quickstep(viewer)
        self.assertEqual(state.cpgen_orbital_cubes, "None")

    @patch("vibeviewer.vq_client.backend")
    @patch("vibeviewer.vq_orca.resolve")
    def test_orca_requires_molecule_and_binary(self, resolve, backend):
        import sys

        backend.return_value.programs.return_value = {
            "cp2k": {"binary": sys.executable},
            "vibeqc": {},
        }
        state = SimpleNamespace(is_periodic=False, calc_orca_version="7.0")
        resolve.return_value.binary = None
        self.assertEqual(set(field_panel.local_engines(state)), {"vibe-qc", "CP2K"})
        resolve.return_value.binary = sys.executable
        self.assertIn("ORCA", field_panel.local_engines(state))
        state.is_periodic = True
        self.assertNotIn("ORCA", field_panel.local_engines(state))
