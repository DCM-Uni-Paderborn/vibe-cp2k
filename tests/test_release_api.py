"""Contract checks that do not require a local CP2K, host, or scheduler."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vibe_cp2k import api, targets
from vibe_cp2k.physics import inspect
from vibe_cp2k.results import describe


class Contract(unittest.TestCase):
    def test_roundtrip(self):
        old = {
            "wf_writer": "Native QVF + density matrix",
            "run": "MOLECULAR_DYNAMICS",
            "md_wavefunction": "Occupied",
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "settings.json"
            api.save_settings(path, old)
            self.assertEqual(json.loads(path.read_text())["schema"], "vibe-cp2k.settings/1")
            expected = {
                "wf_writer": "Portable",
                "wf_density": "On",
                "run": "MD",
                "md_wavefunction": "Occupied",
            }
            self.assertEqual(api.load_settings(path), expected)
            self.assertEqual(old["run"], "MOLECULAR_DYNAMICS")
            with self.assertRaises(FileExistsError):
                api.save_settings(path, old)
        for obj in (
            {"schema": "vibe-cp2k.settings/2", "settings": {}},
            {"schema": api.SCHEMA, "settings": {}, "run": "ENERGY"},
            {"extra_key": 1},
        ):
            with self.assertRaises(ValueError):
                api.settings(obj)

    def test_preflight_syntax(self):
        text = "&FORCE_EVAL\n&DFT\n&PRINT\n&QVF ON\nSPINORS T\n&END QVF\n&END PRINT\n&END DFT\n&END FORCE_EVAL"
        with self.assertRaisesRegex(ValueError, "SOC"):
            inspect(text)
        with self.assertRaisesRegex(ValueError, "FULL_GRID"):
            inspect(
                text.replace("SPINORS T", "").replace(
                    "&PRINT", "&KPOINTS\nFULL_GRID F\n&END KPOINTS\n&PRINT"
                )
            )
        with self.assertRaisesRegex(ValueError, "HYDROSTATICSHOCK"):
            inspect("&MOTION\n&MD\nENSEMBLE HYDROSTATICSHOCK\n&END MD\n&END MOTION")

    def test_site(self):
        with patch.object(targets, "_site", return_value=None):
            self.assertEqual(api.targets(), ["Local"])
            with self.assertRaises(ValueError):
                targets.profile("GPU")
        submit = Mock(return_value="ticket")
        site = SimpleNamespace(queue_targets=lambda: ("GPU",), check=Mock(), submit=submit)
        with (
            patch.object(targets, "_site", return_value=site),
            tempfile.TemporaryDirectory() as work,
        ):
            self.assertEqual(targets.profile("GPU"), {})
            p = Path(work)
            inp = p / "calculation.inp"
            inp.write_text("&QVF ON\n&END QVF")
            with self.assertRaisesRegex(ValueError, "native QVF"):
                targets.submit(p, api.Plan(), "GPU", "viewer", "test")
            site.cp2k_profile = lambda _: {"version": 1, "native_qvf": True, "cpus_per_node": 12}
            with self.assertRaisesRegex(ValueError, "limits"):
                targets.submit(p, api.Plan(16, 1), "GPU", "viewer", "test")
            submit.assert_not_called()
            inp.write_text("# VIBE_CP2K NODES 2\n&QVF ON\n&END QVF")
            self.assertEqual(targets.submit(p, api.Plan(16, 1), "GPU", "viewer", "test"), "ticket")
            submit.assert_called_once()
            site.check.assert_called_once()
            site.cp2k_profile = lambda _: {"version": 1, "private_option": "internal"}
            self.assertEqual(targets.profile("GPU"), {"version": 1})
            for data in (
                {"version": True},
                {"version": 1, "min_memory_mb": 64, "max_memory_mb": 32},
                {"version": 2},
                {"version": 1, "native_qvf": "False"},
                {"version": 1, "cpus_per_node": 0},
            ):
                site.cp2k_profile = Mock(return_value=data)
                with self.assertRaises(ValueError):
                    targets.profile("GPU")

    def test_print_selection(self):
        from vibe_cp2k.provenance import orbital_requests
        from vibe_cp2k.queue_adapter import orbital_source

        body = """&QVF .FALSE.
 FILENAME =skip.qvf
&END QVF
&QVF ON ! output
 ORBITALS ALL
 &EACH
 MD 3
 &END EACH
 FILENAME "=my-file.qvf"  # after the interval
 SPINORS .TRUE.
&END QVF"""
        self.assertEqual(
            list(orbital_requests(body)),
            [("QVF", {"FILENAME": "=my-file.qvf", "SPINORS": ".TRUE."})],
        )
        folder = Path("input")
        self.assertEqual(orbital_source(folder, "test", body, False), folder / "my-file.qvf")
        self.assertIsNone(
            orbital_source(folder, "test", body.replace("=my-file", "=../outside"), False)
        )
        self.assertIsNone(orbital_source(folder, "test", body.replace("QVF ON", "QVF OFF"), False))

    def test_ambiguous_molden(self):
        from vibe_cp2k.queue_adapter import orbital_source

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for i in [1, 2]:
                (folder / f"job-{i}.molden").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous orbital"):
                orbital_source(folder, "job", "&MO_MOLDEN ON\n&END MO_MOLDEN", True)

    def test_numeric_archive(self):
        class Reader:
            def manifest_json(self):
                return {
                    "energies": {"total": {"value": -4.0, "units": "hartree"}},
                    "sections": [
                        {
                            "id": "forces",
                            "kind": "forces",
                            "members": {"gradient": {}, "stress": {}},
                        },
                        {"id": "ir", "kind": "spectra.ir", "members": {"spectrum": {}}},
                        {
                            "id": "trajectory",
                            "kind": "trajectory",
                            "x_cp2k_steps": [1, 3],
                            "members": {"coords": {}, "metadata": {}},
                        },
                        {
                            "id": "wf",
                            "kind": "wavefunction.gto",
                            "members": {"mo_coefficients": {}},
                        },
                    ],
                }

            def read_binary_member(self, sid, name):
                return {"gradient": np.array([[1.0, 0.0, 0.0]]), "stress": np.eye(3) * -2}[name]

            def read_json_member(self, sid, role):
                return {
                    "spectrum": {"frequencies": [34, 70], "intensities": [2, 6], "x_units": "cm-1"},
                    "metadata": {"energies": [-1.0, -2.0]},
                }[role]

            def has_section(self, key):
                return False

        r = Reader()
        self.assertEqual(describe(r, "forces / force (Ha/bohr) · map")["values"], [[-1, 0, 0]])
        self.assertEqual(describe(r, "forces / pressure (Ha/bohr³)")["values"], [2])
        self.assertEqual(describe(r, "ir / intensity (a.u.)")["x"], [34, 70])
        self.assertEqual(describe(r, "trajectory / energy (Ha)")["x"], [1, 3])
        self.assertEqual(describe(r, "Energy / total (hartree)")["values"], [-4.0])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            describe(r, "missing")
